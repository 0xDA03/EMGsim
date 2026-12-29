"""Innervating motor nerve model: 3D fascicular paths, Hursh's Law conduction, and NMJ propagation."""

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
from .pool import (
    MotorUnitPool,
    PoolConfig,
    UNIT_TYPE_LABELS,
    build_pool,
    compute_cst_rate,
    simulate_pool,
)


@dataclass(frozen=True)
class NerveConfig:
    """Anatomical and biophysical parameters of the innervating motor nerve."""

    trunk_length_mm: float = 360.0
    muscle_length_mm: float = 140.0
    muscle_radius_mm: float = 18.0
    muscle_width_ratio: float = 1.0  # width / thickness of the muscle cross-section (1 = round)
    iz_center_mm: float = 70.0
    iz_spread_mm: float = 6.0
    trunk_radius_mm: float = 4.0
    n_fascicles: int = 4
    fascicle_rotation_rad: float = 0.35
    n_path_points: int = 32
    diameter_min_um: float = 7.5
    diameter_max_um: float = 12.5
    hursh_factor: float = 6.0
    nmj_delay_ms: float = 0.8
    nmj_jitter_ms: float = 0.04
    seed: int = 42


@dataclass(frozen=True)
class MotorNerve:
    """3D motor axon trajectories, conduction velocities, and axonal delays for N units."""

    axon_paths_mm: torch.Tensor
    axon_length_mm: torch.Tensor
    axon_diameter_um: torch.Tensor
    conduction_vel_m_s: torch.Tensor
    conduction_delay_ms: torch.Tensor
    fascicle_id: torch.Tensor
    nmj_pos_mm: torch.Tensor


def build_nerve(
    pool: MotorUnitPool,
    config: NerveConfig = NerveConfig(),
) -> MotorNerve:
    """Generate 3D fascicular motor axons and Hursh's Law conduction velocities."""
    n = pool.n_units
    device = pool.area_cm2.device
    gen = torch.Generator(device=device)
    gen.manual_seed(config.seed)

    if n == 1:
        u = torch.zeros(1, device=device, dtype=torch.float32)
    else:
        u = torch.linspace(0.0, 1.0, n, device=device, dtype=torch.float32)

    # Hursh's Law: conduction velocity (m/s) ~ 6 * outer myelinated diameter (um).
    axon_diameter_um = config.diameter_min_um + (config.diameter_max_um - config.diameter_min_um) * u
    conduction_vel_m_s = config.hursh_factor * axon_diameter_um

    # Interleave size-ordered units across fascicles with a seeded shuffle.
    perm = torch.randperm(n, generator=gen, device=device)
    fascicle_id = (perm % config.n_fascicles).to(torch.int32)

    # Arrange fascicle centers in a ring inside the nerve trunk.
    fasc_angles = (
        torch.arange(config.n_fascicles, device=device, dtype=torch.float32)
        * (2.0 * math.pi / max(1, config.n_fascicles))
        + config.fascicle_rotation_rad
    )
    fasc_ring_r = config.trunk_radius_mm * 0.52 if config.n_fascicles > 1 else 0.0
    fasc_cy = fasc_ring_r * torch.cos(fasc_angles)
    fasc_cz = fasc_ring_r * torch.sin(fasc_angles)

    # Golden-angle disk packing of individual axons within their assigned fascicle.
    dy_fasc = torch.zeros(n, device=device, dtype=torch.float32)
    dz_fasc = torch.zeros(n, device=device, dtype=torch.float32)
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    sub_radius = config.trunk_radius_mm * 0.40

    for fid in range(config.n_fascicles):
        idx = (fascicle_id == fid).nonzero(as_tuple=False).flatten()
        m = int(idx.numel())
        if m == 0:
            continue
        k = torch.arange(m, device=device, dtype=torch.float32)
        r = sub_radius * torch.sqrt((k + 0.5) / float(m))
        theta = k * golden_angle
        dy_fasc[idx] = fasc_cy[fid] + r * torch.cos(theta)
        dz_fasc[idx] = fasc_cz[fid] + r * torch.sin(theta)

    # Build smooth 3D trajectories: trunk S-curve (s <= 0.78) then intramuscular arborization (s > 0.78).
    hilum_x = min(25.0, 0.22 * config.muscle_length_mm)
    hilum_z = -0.45 * config.muscle_radius_mm
    root_z = -1.35 * config.muscle_radius_mm
    y_curve_amp = 0.45 * config.muscle_radius_mm

    # Distal NMJ target positions inside the muscle belly innervation zone.
    x_iz = config.iz_center_mm + torch.randn(n, generator=gen, device=device, dtype=torch.float32) * config.iz_spread_mm
    iz_min = max(hilum_x + 4.0, config.iz_center_mm - 0.25 * config.muscle_length_mm)
    iz_max = min(config.muscle_length_mm - 6.0, config.iz_center_mm + 0.25 * config.muscle_length_mm)
    x_iz = torch.clamp(x_iz, min=iz_min, max=max(iz_min + 1.0, iz_max))

    r_mu = 0.80 * config.muscle_radius_mm * torch.sqrt(
        torch.rand(n, generator=gen, device=device, dtype=torch.float32)
    )
    ang_mu = 2.0 * math.pi * torch.rand(n, generator=gen, device=device, dtype=torch.float32)
    y_mu = r_mu * torch.cos(ang_mu)
    z_mu = r_mu * torch.sin(ang_mu) * config.muscle_width_ratio
    nmj_pos_mm = torch.stack([x_iz, y_mu, z_mu], dim=1)

    p = config.n_path_points
    s = torch.linspace(0.0, 1.0, p, device=device, dtype=torch.float32)
    s_split = 0.78

    trunk_mask = s <= s_split
    a = s[trunk_mask] / s_split
    sm_a = 3.0 * a * a - 2.0 * a * a * a
    x_trunk = -config.trunk_length_mm + (hilum_x + config.trunk_length_mm) * a
    y_trunk = y_curve_amp * torch.sin(math.pi * a)
    z_trunk = root_z + (hilum_z - root_z) * sm_a

    b = s[~trunk_mask]
    b = (b - s_split) / (1.0 - s_split)
    sm_b = 3.0 * b * b - 2.0 * b * b * b

    axon_paths_mm = torch.empty((n, p, 3), device=device, dtype=torch.float32)

    # Trunk section: (N, P_trunk)
    n_trunk = int(trunk_mask.sum().item())
    axon_paths_mm[:, :n_trunk, 0] = x_trunk.unsqueeze(0).expand(n, -1)
    axon_paths_mm[:, :n_trunk, 1] = y_trunk.unsqueeze(0) + dy_fasc.unsqueeze(1)
    axon_paths_mm[:, :n_trunk, 2] = z_trunk.unsqueeze(0) + dz_fasc.unsqueeze(1)

    # Branching section from hilum exit to distal NMJ target: (N, P_branch)
    hilum_y_i = dy_fasc.unsqueeze(1)
    hilum_z_i = (hilum_z + dz_fasc).unsqueeze(1)
    axon_paths_mm[:, n_trunk:, 0] = hilum_x + (x_iz.unsqueeze(1) - hilum_x) * b.unsqueeze(0)
    axon_paths_mm[:, n_trunk:, 1] = hilum_y_i + (y_mu.unsqueeze(1) - hilum_y_i) * sm_b.unsqueeze(0)
    axon_paths_mm[:, n_trunk:, 2] = hilum_z_i + (z_mu.unsqueeze(1) - hilum_z_i) * sm_b.unsqueeze(0)

    # Arc length in mm; dividing mm by (m/s) yields ms directly.
    seg_lengths = torch.linalg.norm(torch.diff(axon_paths_mm, dim=1), dim=-1)
    axon_length_mm = seg_lengths.sum(dim=1)
    conduction_delay_ms = axon_length_mm / conduction_vel_m_s

    return MotorNerve(
        axon_paths_mm=axon_paths_mm,
        axon_length_mm=axon_length_mm,
        axon_diameter_um=axon_diameter_um,
        conduction_vel_m_s=conduction_vel_m_s,
        conduction_delay_ms=conduction_delay_ms,
        fascicle_id=fascicle_id,
        nmj_pos_mm=nmj_pos_mm,
    )


def propagate_spikes(
    spike_unit: torch.Tensor,
    spike_sample: torch.Tensor,
    nerve: MotorNerve,
    fs_hz: int,
    n_samples: int,
    config: NerveConfig = NerveConfig(),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Propagate somatic spikes down motor axons and across NMJs on GPU.

    Returns:
        nmj_sample: Arrival sample index at each unit's NMJ, shape (K,) int32.
        in_flight_count: Number of action potentials in transit along axons at each sample, shape (T,) float32.
    """
    device = spike_sample.device
    if spike_sample.numel() == 0:
        return (
            torch.empty(0, device=device, dtype=torch.int32),
            torch.zeros(n_samples, device=device, dtype=torch.float32),
        )

    unit_idx = spike_unit.to(torch.int64)
    axonal_delay_ms = nerve.conduction_delay_ms[unit_idx]

    gen = torch.Generator(device=device)
    gen.manual_seed(config.seed + 100)
    jitter_ms = torch.randn(spike_sample.numel(), generator=gen, device=device, dtype=torch.float32) * config.nmj_jitter_ms
    total_delay_ms = torch.clamp(axonal_delay_ms + config.nmj_delay_ms + jitter_ms, min=0.1)

    samples_per_ms = float(fs_hz) / 1000.0
    nmj_sample = torch.round(spike_sample.to(torch.float32) + total_delay_ms * samples_per_ms).to(torch.int32)

    # Exact in-flight axonal pulse count via O(K + T) difference array.
    axonal_end_sample = torch.round(spike_sample.to(torch.float32) + axonal_delay_ms * samples_per_ms).to(torch.int64)
    start_idx = torch.clamp(spike_sample.to(torch.int64), min=0, max=n_samples - 1)
    starts = torch.bincount(start_idx, minlength=n_samples)

    valid_ends = axonal_end_sample[(axonal_end_sample >= 0) & (axonal_end_sample < n_samples)]
    ends = torch.bincount(valid_ends, minlength=n_samples)
    in_flight_count = torch.cumsum(starts - ends, dim=0).to(torch.float32)

    return nmj_sample, in_flight_count


def main() -> None:
    """Run Step 3 pool + innervating nerve simulation at 10 kHz and export to runs/latest."""
    parser = argparse.ArgumentParser(description="Simulate a motor unit pool and innervating 3D nerve.")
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
    _, _, spike_unit, spike_sample, spinal_cst_hz = simulate_pool(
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
    nmj_sample, in_flight_count = propagate_spikes(
        spike_unit,
        spike_sample,
        nerve,
        fs_hz=args.fs,
        n_samples=t_s.numel(),
        config=nerve_cfg,
    )
    valid_nmj = nmj_sample[(nmj_sample >= 0) & (nmj_sample < t_s.numel())]
    nmj_cst_hz = compute_cst_rate(
        valid_nmj,
        n_samples=t_s.numel(),
        fs_hz=args.fs,
        device=device,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    nerve_ms = (time.perf_counter() - t1) * 1000.0

    signals = torch.stack([I_common, spinal_cst_hz, nmj_cst_hz, in_flight_count], dim=0)
    cst_max = max(float(spinal_cst_hz.max().item()), float(nmj_cst_hz.max().item()))
    in_flight_max = float(in_flight_count.max().item())

    unit_types_spec = [
        {"id": 0, "label": "Type S", "color": "#38bdf8"},
        {"id": 1, "label": "Type FR", "color": "#34d399"},
        {"id": 2, "label": "Type FF", "color": "#f472b6"},
    ]

    summary = {
        "n_units": pool.n_units,
        "total_spikes": int(spike_unit.numel()),
        "nmj_arrivals": int(valid_nmj.numel()),
        "peak_in_flight": int(in_flight_max),
        "soma_compute_ms": round(soma_ms, 2),
        "nerve_compute_ms": round(nerve_ms, 2),
    }

    run_dir = Path("runs") / "latest"
    manifest = {
        "run_name": f"Step 3 — Innervating Nerve ({pool.n_units} Axons, 3D)",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fs_hz": args.fs,
        "duration_s": args.duration,
        "n_samples": int(t_s.numel()),
        "compute_ms": round(soma_ms + nerve_ms, 3),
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
                "name": "Spinal Population Rate (CST)",
                "unit": "sp/s",
                "color": "#a78bfa",
                "ylim": [0.0, round(max(100.0, cst_max * 1.15), 1)],
            },
            {
                "name": "Distal NMJ Arrival Rate (CST)",
                "unit": "sp/s",
                "color": "#34d399",
                "ylim": [0.0, round(max(100.0, cst_max * 1.15), 1)],
            },
            {
                "name": "In-Flight Nerve Impulses",
                "unit": "APs",
                "color": "#38bdf8",
                "ylim": [0.0, round(max(10.0, in_flight_max * 1.15), 1)],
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
        },
    )

    gpu_label = dev_info.get("gpu_name", dev_info["device"])
    print(f"Device: {gpu_label} ({dev_info['device']})")
    print(f"Compute time: soma = {soma_ms:.2f} ms | nerve = {nerve_ms:.2f} ms")
    print(
        f"Spikes propagated: {spike_unit.numel()} -> {valid_nmj.numel()} NMJ arrivals | "
        f"Peak simultaneous in-flight APs: {int(in_flight_max)}"
    )

    diam_cpu = nerve.axon_diameter_um.cpu()
    vel_cpu = nerve.conduction_vel_m_s.cpu()
    len_cpu = nerve.axon_length_mm.cpu()
    delay_cpu = nerve.conduction_delay_ms.cpu()
    type_cpu = pool.unit_type.cpu()

    print("\nAxon Conduction Summary by Motor Unit Type:")
    print("  Type      Units  Diam (um)      Vel (m/s)     Len (mm)       Delay (ms)")
    for tid, label in UNIT_TYPE_LABELS.items():
        mask = type_cpu == tid
        if not mask.any():
            continue
        print(
            f"  {label:<8s}  {int(mask.sum().item()):5d}  "
            f"{diam_cpu[mask].min():.2f}–{diam_cpu[mask].max():.2f}   "
            f"{vel_cpu[mask].min():.1f}–{vel_cpu[mask].max():.1f}    "
            f"{len_cpu[mask].min():.1f}–{len_cpu[mask].max():.1f}  "
            f"{delay_cpu[mask].min():.2f}–{delay_cpu[mask].max():.2f}"
        )

    print(f"\nSaved run to: {out_path.resolve()}")
    print("Hard-refresh your browser (Ctrl+Shift+R) or click 'Reload Run' to explore the 3D nerve!")


if __name__ == "__main__":
    main()
