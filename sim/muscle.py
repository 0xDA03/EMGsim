"""Muscle fiber geometry, motor unit territories, and bidirectional Rosenfalck IAP propagation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
import time

import torch

from .device import device_summary, get_device
from .io import save_run
from .motoneuron import make_trapezoid_current, simulate_soma
from .nerve import MotorNerve, NerveConfig, build_nerve, propagate_spikes
from .pool import (
    MotorUnitPool,
    PoolConfig,
    UNIT_TYPE_LABELS,
    build_pool,
    simulate_pool,
)


@dataclass(frozen=True)
class MuscleConfig:
    """Anatomical and physiological parameters for muscle fibers and motor unit territories."""

    min_fibers_per_mu: int = 20
    max_fibers_per_mu: int = 400
    territory_radius_min_mm: float = 3.5
    territory_radius_max_mm: float = 10.5
    tendon_jitter_mm: float = 3.0
    endplate_scatter_mm: float = 2.5
    cv_min_m_s: float = 3.2
    cv_max_m_s: float = 5.0
    cv_jitter_m_s: float = 0.15
    display_fibers_per_mu_min: int = 4
    display_fibers_max_total: int = 1200
    seed: int = 42


@dataclass(frozen=True)
class MuscleFibers:
    """Full 3D muscle fiber population across all N motor units."""

    n_fibers: int
    mu_fiber_count: torch.Tensor
    mu_territory_radius_mm: torch.Tensor
    fiber_mu: torch.Tensor
    x_start_mm: torch.Tensor
    x_end_mm: torch.Tensor
    x_iz_mm: torch.Tensor
    y_mm: torch.Tensor
    z_mm: torch.Tensor
    cv_m_s: torch.Tensor


def rosenfalck_iap_mV(z_mm: torch.Tensor) -> torch.Tensor:
    """Analytical Rosenfalck (1969) intracellular action potential V_m(z) in mV.

    z_mm is distance (mm) behind the propagating depolarization wavefront; z <= 0 is at rest (-90 mV).
    """
    z = torch.clamp(z_mm, min=0.0)
    return 96.0 * (z * z * z) * torch.exp(-z) - 90.0


def rosenfalck_current_source(z_mm: torch.Tensor) -> torch.Tensor:
    """Analytical second spatial derivative d^2 V_m / dz^2 of the Rosenfalck IAP (mV / mm^2)."""
    z = torch.clamp(z_mm, min=0.0)
    return 96.0 * z * (6.0 - 6.0 * z + z * z) * torch.exp(-z)


def build_muscle(
    pool: MotorUnitPool,
    nerve: MotorNerve,
    nerve_cfg: NerveConfig = NerveConfig(),
    config: MuscleConfig = MuscleConfig(),
) -> MuscleFibers:
    """Generate 3D muscle fibers distributed across size-ordered motor unit territories."""
    n_units = pool.n_units
    device = pool.area_cm2.device
    gen = torch.Generator(device=device)
    gen.manual_seed(config.seed + 200)

    if n_units == 1:
        u = torch.zeros(1, device=device, dtype=torch.float32)
    else:
        u = torch.linspace(0.0, 1.0, n_units, device=device, dtype=torch.float32)

    # Fuglevand-style exponential innervation ratio across size order.
    ratio = config.max_fibers_per_mu / float(max(1, config.min_fibers_per_mu))
    mu_fiber_count = torch.round(
        float(config.min_fibers_per_mu) * torch.pow(torch.tensor(ratio, device=device, dtype=torch.float32), u)
    ).to(torch.int32)

    # Territory radius scales with sqrt(innervation ratio).
    sqrt_cnt = torch.sqrt(mu_fiber_count.to(torch.float32))
    s_min = float(sqrt_cnt.min().item())
    s_max = float(sqrt_cnt.max().item())
    if s_max > s_min + 1e-6:
        s_norm = (sqrt_cnt - s_min) / (s_max - s_min)
    else:
        s_norm = torch.zeros_like(sqrt_cnt)
    mu_territory_radius_mm = (
        config.territory_radius_min_mm
        + (config.territory_radius_max_mm - config.territory_radius_min_mm) * s_norm
    )

    fiber_mu = torch.repeat_interleave(
        torch.arange(n_units, device=device, dtype=torch.int32),
        mu_fiber_count.to(torch.int64),
    )
    n_fibers = int(fiber_mu.numel())
    mu_idx = fiber_mu.to(torch.int64)

    # Place fibers inside each MU's transverse circular territory while staying strictly inside the muscle belly.
    terr_r = mu_territory_radius_mm[mu_idx]
    max_cyl_r = 0.96 * nerve_cfg.muscle_radius_mm

    mu_cy = nerve.nmj_pos_mm[:, 1]
    mu_cz = nerve.nmj_pos_mm[:, 2]
    mu_cr = torch.hypot(mu_cy, mu_cz)
    max_center_r = torch.clamp(max_cyl_r - 0.55 * mu_territory_radius_mm, min=0.8)
    shrink = torch.where(mu_cr > max_center_r, max_center_r / torch.clamp(mu_cr, min=1e-6), torch.ones_like(mu_cr))
    center_y = (mu_cy * shrink)[mu_idx]
    center_z = (mu_cz * shrink)[mu_idx]

    r_off = terr_r * torch.sqrt(torch.rand(n_fibers, generator=gen, device=device, dtype=torch.float32))
    theta = 2.0 * math.pi * torch.rand(n_fibers, generator=gen, device=device, dtype=torch.float32)
    y_mm = center_y + r_off * torch.cos(theta)
    z_mm = center_z + r_off * torch.sin(theta)

    for _ in range(4):
        outside = (y_mm * y_mm + z_mm * z_mm) > (max_cyl_r * max_cyl_r)
        m_out = int(outside.sum().item())
        if m_out == 0:
            break
        r_re = terr_r[outside] * torch.sqrt(torch.rand(m_out, generator=gen, device=device, dtype=torch.float32))
        th_re = 2.0 * math.pi * torch.rand(m_out, generator=gen, device=device, dtype=torch.float32)
        y_mm[outside] = center_y[outside] + r_re * torch.cos(th_re)
        z_mm[outside] = center_z[outside] + r_re * torch.sin(th_re)

    # Safety radial clamp for any edge-case points still outside cylinder boundary.
    rad_xy = torch.hypot(y_mm, z_mm)
    clamp_mask = rad_xy > max_cyl_r
    if clamp_mask.any():
        scale = max_cyl_r / rad_xy[clamp_mask]
        y_mm[clamp_mask] = y_mm[clamp_mask] * scale
        z_mm[clamp_mask] = z_mm[clamp_mask] * scale

    # Longitudinal fiber extent (proximal & distal tendons) and scattered endplate band.
    x_start_mm = torch.clamp(
        torch.randn(n_fibers, generator=gen, device=device, dtype=torch.float32) * config.tendon_jitter_mm,
        min=-10.0,
        max=10.0,
    )
    x_end_mm = torch.clamp(
        nerve_cfg.muscle_length_mm
        + torch.randn(n_fibers, generator=gen, device=device, dtype=torch.float32) * config.tendon_jitter_mm,
        min=nerve_cfg.muscle_length_mm - 10.0,
        max=nerve_cfg.muscle_length_mm + 10.0,
    )
    x_iz_raw = (
        nerve.nmj_pos_mm[mu_idx, 0]
        + torch.randn(n_fibers, generator=gen, device=device, dtype=torch.float32) * config.endplate_scatter_mm
    )
    endplate_margin = min(15.0, 0.20 * nerve_cfg.muscle_length_mm)
    x_iz_mm = torch.minimum(
        torch.maximum(x_iz_raw, x_start_mm + endplate_margin),
        x_end_mm - endplate_margin,
    )

    # Muscle fiber conduction velocity increases with motor unit size + small within-unit scatter.
    cv_base = config.cv_min_m_s + (config.cv_max_m_s - config.cv_min_m_s) * u[mu_idx]
    cv_m_s = torch.clamp(
        cv_base + torch.randn(n_fibers, generator=gen, device=device, dtype=torch.float32) * config.cv_jitter_m_s,
        min=2.0,
    )

    return MuscleFibers(
        n_fibers=n_fibers,
        mu_fiber_count=mu_fiber_count,
        mu_territory_radius_mm=mu_territory_radius_mm,
        fiber_mu=fiber_mu,
        x_start_mm=x_start_mm,
        x_end_mm=x_end_mm,
        x_iz_mm=x_iz_mm,
        y_mm=y_mm,
        z_mm=z_mm,
        cv_m_s=cv_m_s,
    )


def compute_active_fiber_count(
    spike_unit: torch.Tensor,
    nmj_sample: torch.Tensor,
    muscle: MuscleFibers,
    fs_hz: int,
    n_samples: int,
) -> torch.Tensor:
    """Compute total number of muscle fibers actively propagating an IAP at each sample."""
    device = nmj_sample.device
    if nmj_sample.numel() == 0:
        return torch.zeros(n_samples, device=device, dtype=torch.float32)

    n_units = muscle.mu_fiber_count.numel()
    # Per-MU maximum branch transit time (ms) until wavefronts extinguish at both tendons.
    branch_len = torch.maximum(muscle.x_iz_mm - muscle.x_start_mm, muscle.x_end_mm - muscle.x_iz_mm)
    transit_per_fiber_ms = branch_len / muscle.cv_m_s
    mu_idx = muscle.fiber_mu.to(torch.int64)
    mu_transit_sum = torch.zeros(n_units, device=device, dtype=torch.float32)
    mu_transit_sum.scatter_add_(0, mu_idx, transit_per_fiber_ms)
    mu_mean_transit_ms = mu_transit_sum / muscle.mu_fiber_count.to(torch.float32)

    valid = (nmj_sample >= 0) & (nmj_sample < n_samples)
    if not valid.any():
        return torch.zeros(n_samples, device=device, dtype=torch.float32)

    u_valid = spike_unit[valid].to(torch.int64)
    s_valid = nmj_sample[valid].to(torch.int64)
    weights = muscle.mu_fiber_count[u_valid].to(torch.float32)

    starts = torch.bincount(s_valid, weights=weights, minlength=n_samples)
    end_samples = s_valid + torch.round(mu_mean_transit_ms[u_valid] * (float(fs_hz) / 1000.0)).to(torch.int64)
    end_mask = (end_samples >= 0) & (end_samples < n_samples)
    ends = torch.bincount(end_samples[end_mask], weights=weights[end_mask], minlength=n_samples)

    return torch.cumsum(starts - ends, dim=0).to(torch.float32)


def simulate_single_fiber_iap(
    fiber_idx: int,
    nmj_samples_for_mu: torch.Tensor,
    muscle: MuscleFibers,
    t_s: torch.Tensor,
    x_obs_mm: float,
    fs_hz: int = 10_000,
) -> torch.Tensor:
    """Evaluate exact Rosenfalck IAP V_m(t) at longitudinal coordinate x_obs_mm on one fiber."""
    x_start = float(muscle.x_start_mm[fiber_idx].item())
    x_end = float(muscle.x_end_mm[fiber_idx].item())
    if x_obs_mm < x_start or x_obs_mm > x_end or nmj_samples_for_mu.numel() == 0:
        return torch.full_like(t_s, -90.0)

    x_iz = float(muscle.x_iz_mm[fiber_idx].item())
    cv = float(muscle.cv_m_s[fiber_idx].item())
    dist_mm = abs(x_obs_mm - x_iz)

    t_arrive_s = nmj_samples_for_mu.to(device=t_s.device, dtype=torch.float32) / float(fs_hz) + (dist_mm / cv) * 0.001
    # z_mm is distance (mm) behind the propagating wavefront at observation site x_obs_mm.
    z_mm = (t_s.unsqueeze(0) - t_arrive_s.unsqueeze(1)) * (1000.0 * cv)
    depol = rosenfalck_iap_mV(z_mm) + 90.0
    return depol.sum(dim=0) - 90.0


def select_display_fibers(
    muscle: MuscleFibers,
    config: MuscleConfig = MuscleConfig(),
) -> torch.Tensor:
    """Select a stratified subset of real fibers across all motor units for 3D rendering."""
    counts = muscle.mu_fiber_count.cpu().tolist()
    n_units = len(counts)
    total_target = min(config.display_fibers_max_total, muscle.n_fibers)

    # Guarantee minimum fibers per MU, then allocate remaining budget proportionally to innervation ratio.
    alloc = [min(c, config.display_fibers_per_mu_min) for c in counts]
    used = sum(alloc)
    rem_budget = max(0, total_target - used)

    if rem_budget > 0:
        spare_cap = [max(0, c - a) for c, a in zip(counts, alloc)]
        total_spare = sum(spare_cap)
        if total_spare > 0:
            extra = [min(sc, int(math.floor(rem_budget * (sc / total_spare)))) for sc in spare_cap]
            for i in range(n_units):
                alloc[i] += extra[i]

    selected_chunks = []
    offset = 0
    for u, c in enumerate(counts):
        k = alloc[u]
        if k > 0:
            if k >= c:
                idx = torch.arange(offset, offset + c, dtype=torch.int64)
            else:
                idx = offset + torch.linspace(0, c - 1, k, dtype=torch.float32).round().to(torch.int64)
            selected_chunks.append(idx)
        offset += c

    if not selected_chunks:
        return torch.empty(0, device=muscle.fiber_mu.device, dtype=torch.int64)
    return torch.cat(selected_chunks).to(device=muscle.fiber_mu.device)


def main() -> None:
    """Run Steps 2 -> 3 -> 4 pipeline at 10 kHz and export to runs/latest."""
    parser = argparse.ArgumentParser(description="Simulate motor unit pool, nerve, and 3D muscle fibers.")
    parser.add_argument("--n-units", type=int, default=120, help="Number of motor units")
    parser.add_argument("--peak-nA", type=float, default=26.0, help="Peak common synaptic drive (nA)")
    parser.add_argument("--duration", type=float, default=2.0, help="Simulation duration (s)")
    parser.add_argument("--noise", type=float, default=1.2, help="OU synaptic noise std (nA)")
    parser.add_argument("--trunk-mm", type=float, default=360.0, help="Nerve trunk length (mm)")
    parser.add_argument("--fs", type=int, default=10_000, help="Recording sampling rate (Hz)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    device = get_device(prefer_cuda=True)
    dev_info = device_summary(device)

    pool_cfg = PoolConfig(n_units=args.n_units, noise_std_nA=args.noise, seed=args.seed)
    nerve_cfg = NerveConfig(trunk_length_mm=args.trunk_mm, seed=args.seed)
    muscle_cfg = MuscleConfig(seed=args.seed)

    pool = build_pool(pool_cfg, device=device)
    nerve = build_nerve(pool, config=nerve_cfg)

    t_s, I_common = make_trapezoid_current(
        duration_s=args.duration,
        fs_hz=args.fs,
        peak_nA=args.peak_nA,
        t_rest_pre=0.15,
        t_ramp_up=0.65,
        t_hold=0.40,
        t_ramp_down=0.65,
        noise_std_nA=0.0,
        device=device,
    )

    # Warm up Warp CUDA kernel before timing.
    _ = simulate_soma(
        I_common[:64].unsqueeze(0).expand(pool.n_units, -1),
        fs_hz=args.fs,
        substeps=2,
        area_cm2=pool.area_cm2,
        g_Ks=pool.g_Ks,
        tau_ahp_ms=pool.tau_ahp_ms,
    )

    t0 = time.perf_counter()
    _, _, spike_unit, spike_sample, _ = simulate_pool(
        I_common,
        pool,
        fs_hz=args.fs,
        substeps=2,
        config=pool_cfg,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    soma_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    nmj_sample, _ = propagate_spikes(
        spike_unit,
        spike_sample,
        nerve,
        fs_hz=args.fs,
        n_samples=t_s.numel(),
        config=nerve_cfg,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    nerve_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    muscle = build_muscle(pool, nerve, nerve_cfg=nerve_cfg, config=muscle_cfg)
    active_fibers = compute_active_fiber_count(
        spike_unit,
        nmj_sample,
        muscle,
        fs_hz=args.fs,
        n_samples=t_s.numel(),
    )

    x_obs_mm = 105.0
    first_fiber_small = 0
    first_fiber_large = int((muscle.fiber_mu == (pool.n_units - 1)).nonzero(as_tuple=False)[0].item())

    nmj_small = nmj_sample[spike_unit == 0]
    nmj_large = nmj_sample[spike_unit == (pool.n_units - 1)]
    iap_small = simulate_single_fiber_iap(first_fiber_small, nmj_small, muscle, t_s, x_obs_mm=x_obs_mm, fs_hz=args.fs)
    iap_large = simulate_single_fiber_iap(first_fiber_large, nmj_large, muscle, t_s, x_obs_mm=x_obs_mm, fs_hz=args.fs)

    disp_idx = select_display_fibers(muscle, config=muscle_cfg)
    fiber_geom = torch.stack(
        [
            muscle.x_start_mm[disp_idx],
            muscle.x_end_mm[disp_idx],
            muscle.x_iz_mm[disp_idx],
            muscle.y_mm[disp_idx],
            muscle.z_mm[disp_idx],
            muscle.cv_m_s[disp_idx],
        ],
        dim=1,
    ).contiguous()
    fiber_mu_disp = muscle.fiber_mu[disp_idx].contiguous()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    muscle_ms = (time.perf_counter() - t2) * 1000.0

    signals = torch.stack([I_common, active_fibers, iap_small, iap_large], dim=0)
    active_max = float(active_fibers.max().item())

    unit_types_spec = [
        {"id": 0, "label": "Type S", "color": "#38bdf8"},
        {"id": 1, "label": "Type FR", "color": "#34d399"},
        {"id": 2, "label": "Type FF", "color": "#f472b6"},
    ]

    summary = {
        "n_units": pool.n_units,
        "total_fibers": muscle.n_fibers,
        "display_fibers": int(disp_idx.numel()),
        "total_spikes": int(spike_unit.numel()),
        "peak_active_fibers": int(round(active_max)),
        "soma_compute_ms": round(soma_ms, 2),
        "nerve_compute_ms": round(nerve_ms, 2),
        "muscle_compute_ms": round(muscle_ms, 2),
    }

    run_dir = Path("runs") / "latest"
    manifest = {
        "run_name": f"Step 4 — Muscle Fibers ({muscle.n_fibers:,} Fibers, Rosenfalck IAP)",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fs_hz": args.fs,
        "duration_s": args.duration,
        "n_samples": int(t_s.numel()),
        "compute_ms": round(soma_ms + nerve_ms + muscle_ms, 3),
        "device": dev_info,
        "summary": summary,
        "raster": {
            "title": "Spinal Motoneuron Pool Spike Raster",
            "n_units": pool.n_units,
            "types": unit_types_spec,
        },
        "scene3d": {
            "units": "mm",
            "n_units": pool.n_units,
            "n_path_points": nerve_cfg.n_path_points,
            "muscle": {
                "x_start": 0.0,
                "x_end": nerve_cfg.muscle_length_mm,
                "radius": nerve_cfg.muscle_radius_mm,
                "iz_center": nerve_cfg.iz_center_mm,
            },
            "nerve": {
                "trunk_x_start": -nerve_cfg.trunk_length_mm,
                "nmj_delay_ms": nerve_cfg.nmj_delay_ms,
            },
            "fibers": {
                "n_total": muscle.n_fibers,
                "n_display": int(disp_idx.numel()),
                "wave_length_mm": 8.0,
            },
            "types": unit_types_spec,
        },
        "channels": [
            {
                "name": "Common Synaptic Drive (I_common)",
                "unit": "nA",
                "color": "#fbbf24",
                "ylim": [0.0, round(max(30.0, args.peak_nA * 1.15), 2)],
            },
            {
                "name": "Active Propagating Muscle Fibers",
                "unit": "fibers",
                "color": "#34d399",
                "ylim": [0.0, round(max(100.0, active_max * 1.15), 0)],
            },
            {
                "name": f"MU #1 (Type S) Fiber IAP @ x={int(x_obs_mm)}mm",
                "unit": "mV",
                "color": "#38bdf8",
                "ylim": [-98.0, 48.0],
            },
            {
                "name": f"MU #{pool.n_units} (Type FF) Fiber IAP @ x={int(x_obs_mm)}mm",
                "unit": "mV",
                "color": "#f472b6",
                "ylim": [-98.0, 48.0],
            },
        ],
    }

    out_path = save_run(
        run_dir,
        manifest,
        {
            "time": t_s,
            "signals": signals,
            "spike_unit": spike_unit,
            "spike_sample": spike_sample,
            "nmj_sample": nmj_sample,
            "unit_type": pool.unit_type,
            "axon_paths": nerve.axon_paths_mm,
            "axon_delay_ms": nerve.conduction_delay_ms,
            "axon_vel_m_s": nerve.conduction_vel_m_s,
            "fiber_geom": fiber_geom,
            "fiber_mu": fiber_mu_disp,
            "mu_fiber_count": muscle.mu_fiber_count,
        },
    )

    gpu_label = dev_info.get("gpu_name", dev_info["device"])
    print(f"Device: {gpu_label} ({dev_info['device']})")
    print(f"Compute time: soma = {soma_ms:.2f} ms | nerve = {nerve_ms:.2f} ms | muscle = {muscle_ms:.2f} ms")
    print(
        f"Muscle fibers: {muscle.n_fibers:,} total across {pool.n_units} MUs "
        f"({disp_idx.numel()} exported for 3D) | Peak active fibers: {int(round(active_max)):,}"
    )
    print(
        f"Single-fiber IAP checks @ x={x_obs_mm:.0f} mm: "
        f"MU#1 [{iap_small.min():.2f}, {iap_small.max():.2f}] mV | "
        f"MU#{pool.n_units} [{iap_large.min():.2f}, {iap_large.max():.2f}] mV"
    )

    cnt_cpu = muscle.mu_fiber_count.cpu()
    rad_cpu = muscle.mu_territory_radius_mm.cpu()
    type_cpu = pool.unit_type.cpu()
    f_mu_cpu = muscle.fiber_mu.cpu()
    f_cv_cpu = muscle.cv_m_s.cpu()
    f_branch_cpu = torch.maximum(muscle.x_iz_mm - muscle.x_start_mm, muscle.x_end_mm - muscle.x_iz_mm).cpu()
    f_transit_cpu = f_branch_cpu / f_cv_cpu

    print("\nMuscle Fiber Summary by Motor Unit Type:")
    print("  Type      MUs  Fibers/MU    TotalFibers  TerrRad(mm)  CV (m/s)    Transit (ms)")
    for tid, label in UNIT_TYPE_LABELS.items():
        mu_mask = type_cpu == tid
        if not mu_mask.any():
            continue
        f_mask = torch.isin(f_mu_cpu, mu_mask.nonzero(as_tuple=False).flatten())
        print(
            f"  {label:<8s}  {int(mu_mask.sum().item()):3d}  "
            f"{int(cnt_cpu[mu_mask].min()):4d}–{int(cnt_cpu[mu_mask].max()):<4d}    "
            f"{int(cnt_cpu[mu_mask].sum()):11,d}  "
            f"{rad_cpu[mu_mask].min():4.1f}–{rad_cpu[mu_mask].max():<4.1f}    "
            f"{f_cv_cpu[f_mask].min():.2f}–{f_cv_cpu[f_mask].max():.2f}   "
            f"{f_transit_cpu[f_mask].min():4.1f}–{f_transit_cpu[f_mask].max():.1f}"
        )

    print(f"\nSaved run to: {out_path.resolve()}")
    print("Hard-refresh your browser (Ctrl+Shift+R) or click 'Reload Run' to see 3D muscle fiber waves!")


if __name__ == "__main__":
    main()
