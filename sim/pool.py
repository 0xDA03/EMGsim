"""Motor unit pool simulation with Henneman size-ordered recruitment and rate coding."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from .device import device_summary, get_device
from .io import save_run
from .motoneuron import SomaParams, make_trapezoid_current, simulate_soma

UNIT_TYPE_LABELS = {0: "Type S", 1: "Type FR", 2: "Type FF"}


@dataclass(frozen=True)
class PoolConfig:
    """Configuration for a heterogeneous spinal alpha-motoneuron pool."""

    n_units: int = 120
    area_min_cm2: float = 0.5e-3
    area_max_cm2: float = 3.0e-3
    tau_ahp_slow_ms: float = 80.0
    tau_ahp_fast_ms: float = 35.0
    g_ks_slow: float = 8.0
    g_ks_fast: float = 5.5
    frac_s: float = 0.50
    frac_fr: float = 0.25
    noise_std_nA: float = 1.2
    noise_tau_s: float = 0.005
    seed: int = 42


@dataclass(frozen=True)
class MotorUnitPool:
    """Biophysical properties of N size-ordered motor units (0 = smallest, N-1 = largest)."""

    n_units: int
    area_cm2: torch.Tensor
    g_Ks: torch.Tensor
    tau_ahp_ms: torch.Tensor
    unit_type: torch.Tensor


def build_pool(config: PoolConfig, device: torch.device | str) -> MotorUnitPool:
    """Create a size-ordered motor unit pool spanning Type S, FR, and FF units."""
    n = config.n_units
    if n < 1:
        raise ValueError(f"n_units must be >= 1, got {n}")

    if n == 1:
        u = torch.zeros(1, device=device, dtype=torch.float32)
    else:
        u = torch.linspace(0.0, 1.0, n, device=device, dtype=torch.float32)

    area_cm2 = config.area_min_cm2 * torch.pow(
        torch.tensor(config.area_max_cm2 / config.area_min_cm2, device=device, dtype=torch.float32),
        u,
    )
    tau_ahp_ms = config.tau_ahp_slow_ms - (config.tau_ahp_slow_ms - config.tau_ahp_fast_ms) * u
    g_Ks = config.g_ks_slow - (config.g_ks_slow - config.g_ks_fast) * u

    unit_type = torch.full((n,), 2, device=device, dtype=torch.int32)
    unit_type[u < (config.frac_s + config.frac_fr)] = 1
    unit_type[u < config.frac_s] = 0

    return MotorUnitPool(
        n_units=n,
        area_cm2=area_cm2,
        g_Ks=g_Ks,
        tau_ahp_ms=tau_ahp_ms,
        unit_type=unit_type,
    )


def generate_synaptic_inputs(
    I_common: torch.Tensor,
    pool: MotorUnitPool,
    fs_hz: int,
    config: PoolConfig,
) -> torch.Tensor:
    """Combine common synaptic drive with per-unit band-limited Ornstein-Uhlenbeck noise."""
    n_samples = I_common.numel()
    device = I_common.device

    if config.noise_std_nA <= 0.0:
        return torch.clamp(I_common.unsqueeze(0).expand(pool.n_units, -1), min=0.0).contiguous()

    gen = torch.Generator(device=device)
    gen.manual_seed(config.seed)
    white = torch.randn((pool.n_units, n_samples), generator=gen, device=device, dtype=torch.float32)

    # Causal exponential OU filter normalized so output noise has unit variance prior to scaling.
    kern_len = max(2, int(round(8.0 * config.noise_tau_s * fs_hz)))
    k = torch.arange(kern_len, device=device, dtype=torch.float32)
    kern = torch.exp(-k / max(1e-6, config.noise_tau_s * float(fs_hz)))
    kern = kern / torch.sqrt((kern * kern).sum())

    padded = F.pad(white.unsqueeze(1), (kern_len - 1, 0))
    ou_noise = F.conv1d(padded, kern.flip(0).view(1, 1, -1)).squeeze(1)

    # Larger somas receive proportionally scaled synaptic noise; envelope gates resting noise.
    max_drive = float(I_common.max().item())
    if max_drive > 1e-6:
        drive_env = 0.2 + 0.8 * (I_common / max_drive)
    else:
        drive_env = torch.ones_like(I_common)

    unit_scale = config.noise_std_nA * torch.sqrt(pool.area_cm2 / 1e-3)
    noise = ou_noise * unit_scale.unsqueeze(1) * drive_env.unsqueeze(0)
    return torch.clamp(I_common.unsqueeze(0) + noise, min=0.0).contiguous()


def extract_pool_spikes(
    V_pool: torch.Tensor,
    threshold_mV: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Detect upward threshold crossings across the pool, returning (spike_unit, spike_sample)."""
    crossings = (V_pool[:, :-1] < threshold_mV) & (V_pool[:, 1:] >= threshold_mV)
    spike_unit, spike_sample = crossings.nonzero(as_tuple=True)
    return spike_unit.to(torch.int32), (spike_sample + 1).to(torch.int32)


def compute_cst_rate(
    spike_sample: torch.Tensor,
    n_samples: int,
    fs_hz: int,
    window_ms: float = 50.0,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Compute smoothed Cumulative Spike Train (CST) population firing rate in spikes/s."""
    counts = torch.bincount(
        spike_sample.to(device=device, dtype=torch.int64),
        minlength=n_samples,
    ).to(torch.float32)

    win_len = max(3, int(round(window_ms * float(fs_hz) / 1000.0)) | 1)
    win = torch.hann_window(win_len, periodic=False, device=device, dtype=torch.float32)
    win = win / win.sum()

    cst_per_sample = F.conv1d(
        counts.view(1, 1, -1),
        win.view(1, 1, -1),
        padding=win_len // 2,
    ).view(-1)
    return cst_per_sample * float(fs_hz)


def simulate_pool(
    I_common: torch.Tensor,
    pool: MotorUnitPool,
    fs_hz: int = 10_000,
    substeps: int = 2,
    config: PoolConfig = PoolConfig(),
    soma_params: SomaParams = SomaParams(),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the full motor unit pool soma simulation and extract spikes + CST rate."""
    I_pool = generate_synaptic_inputs(I_common, pool, fs_hz=fs_hz, config=config)
    V_pool, g_ks_pool = simulate_soma(
        I_pool,
        fs_hz=fs_hz,
        substeps=substeps,
        params=soma_params,
        area_cm2=pool.area_cm2,
        g_Ks=pool.g_Ks,
        tau_ahp_ms=pool.tau_ahp_ms,
    )
    spike_unit, spike_sample = extract_pool_spikes(V_pool, threshold_mV=0.0)
    cst_hz = compute_cst_rate(
        spike_sample,
        n_samples=I_common.numel(),
        fs_hz=fs_hz,
        device=I_common.device,
    )
    return V_pool, g_ks_pool, spike_unit, spike_sample, cst_hz


def main() -> None:
    """Run Step 2 motor unit pool simulation at 10 kHz and export to runs/latest."""
    parser = argparse.ArgumentParser(description="Simulate a size-ordered motor unit pool.")
    parser.add_argument("--n-units", type=int, default=120, help="Number of motor units in the pool")
    parser.add_argument("--peak-nA", type=float, default=26.0, help="Peak common synaptic drive (nA)")
    parser.add_argument("--duration", type=float, default=2.0, help="Simulation duration (s)")
    parser.add_argument("--noise", type=float, default=1.2, help="OU synaptic noise std (nA)")
    parser.add_argument("--fs", type=int, default=10_000, help="Recording sampling rate (Hz)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for synaptic noise")
    args = parser.parse_args()

    device = get_device(prefer_cuda=True)
    dev_info = device_summary(device)

    config = PoolConfig(n_units=args.n_units, noise_std_nA=args.noise, seed=args.seed)
    pool = build_pool(config, device=device)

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

    # Warm up Warp CUDA kernel before timing the full pool run.
    _ = simulate_soma(
        I_common[:64].unsqueeze(0).expand(pool.n_units, -1),
        fs_hz=args.fs,
        substeps=2,
        area_cm2=pool.area_cm2,
        g_Ks=pool.g_Ks,
        tau_ahp_ms=pool.tau_ahp_ms,
    )

    t0 = time.perf_counter()
    V_pool, _, spike_unit, spike_sample, cst_hz = simulate_pool(
        I_common,
        pool,
        fs_hz=args.fs,
        substeps=2,
        config=config,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Export 4 representative 2D channels alongside the full-pool spike raster.
    v_small = V_pool[0]
    v_large = V_pool[-1]
    signals = torch.stack([I_common, cst_hz, v_small, v_large], dim=0)

    n_total_spikes = int(spike_unit.numel())
    unit_counts = torch.bincount(spike_unit.to(torch.int64), minlength=pool.n_units)
    recruited_mask = unit_counts > 0
    recruited_total = int(recruited_mask.sum().item())
    recruited_by_type = {
        label: int((recruited_mask & (pool.unit_type == tid)).sum().item())
        for tid, label in UNIT_TYPE_LABELS.items()
    }
    total_by_type = {
        label: int((pool.unit_type == tid).sum().item())
        for tid, label in UNIT_TYPE_LABELS.items()
    }
    cst_max = float(cst_hz.max().item())

    summary = {
        "n_units": pool.n_units,
        "recruited_units": recruited_total,
        "recruited_by_type": recruited_by_type,
        "total_spikes": n_total_spikes,
        "peak_cst_sp_s": round(cst_max, 1),
    }

    run_dir = Path("runs") / "latest"
    manifest = {
        "run_name": f"Step 2 — Motor Unit Pool ({pool.n_units} MUs, Size-Ordered)",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fs_hz": args.fs,
        "duration_s": args.duration,
        "n_samples": int(t_s.numel()),
        "compute_ms": round(elapsed_ms, 3),
        "device": dev_info,
        "summary": summary,
        "raster": {
            "title": "Motor Unit Pool Spike Raster",
            "n_units": pool.n_units,
            "types": [
                {"id": 0, "label": "Type S", "color": "#38bdf8"},
                {"id": 1, "label": "Type FR", "color": "#34d399"},
                {"id": 2, "label": "Type FF", "color": "#f472b6"},
            ],
        },
        "channels": [
            {
                "name": "Common Synaptic Drive (I_common)",
                "unit": "nA",
                "color": "#fbbf24",
                "ylim": [0.0, round(max(30.0, args.peak_nA * 1.15), 2)],
            },
            {
                "name": "Population Firing Rate (CST)",
                "unit": "sp/s",
                "color": "#a78bfa",
                "ylim": [0.0, round(max(100.0, cst_max * 1.15), 1)],
            },
            {
                "name": "MU #1 (Type S) — V_m",
                "unit": "mV",
                "color": "#38bdf8",
                "ylim": [-85.0, 50.0],
            },
            {
                "name": f"MU #{pool.n_units} (Type FF) — V_m",
                "unit": "mV",
                "color": "#f472b6",
                "ylim": [-85.0, 50.0],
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
            "unit_type": pool.unit_type,
        },
    )

    gpu_label = dev_info.get("gpu_name", dev_info["device"])
    print(f"Device: {gpu_label} ({dev_info['device']})")
    print(f"Pool compute time: {elapsed_ms:.2f} ms ({pool.n_units} MUs, {args.fs} Hz, {t_s.numel()} samples)")
    print(
        f"Recruited: {recruited_total}/{pool.n_units} MUs "
        f"(S: {recruited_by_type['Type S']}/{total_by_type['Type S']}, "
        f"FR: {recruited_by_type['Type FR']}/{total_by_type['Type FR']}, "
        f"FF: {recruited_by_type['Type FF']}/{total_by_type['Type FF']})"
    )
    print(f"Total spikes: {n_total_spikes} | Peak CST rate: {cst_max:.1f} sp/s")

    # Print representative motor units across the size gradient.
    sample_ids_cpu = spike_sample.cpu()
    sample_units_cpu = spike_unit.cpu()
    I_cpu = I_common.cpu()
    area_cpu = pool.area_cm2.cpu()
    tau_cpu = pool.tau_ahp_ms.cpu()
    type_cpu = pool.unit_type.cpu()

    rep_indices = sorted({0, pool.n_units // 4, pool.n_units // 2, (3 * pool.n_units) // 4, pool.n_units - 1})
    print("\nRepresentative Motor Units:")
    print("  MU#  Type     Area(1e-3cm2)  AHP(ms)  t_rec(s)  I_rec(nA)  Spikes  Mean(Hz)  Max(Hz)  HoldCV")
    for uid in rep_indices:
        sp = sample_ids_cpu[sample_units_cpu == uid]
        t_label = UNIT_TYPE_LABELS[int(type_cpu[uid].item())]
        a_val = float(area_cpu[uid].item()) * 1e3
        tau_val = float(tau_cpu[uid].item())
        if sp.numel() >= 1:
            idx0 = int(sp[0].item())
            t_rec = idx0 / float(args.fs)
            i_rec = float(I_cpu[idx0].item())
        else:
            t_rec = i_rec = 0.0
        if sp.numel() >= 2:
            isis = torch.diff(sp.to(torch.float32)) / float(args.fs)
            rates = 1.0 / isis
            mean_hz = float(rates.mean().item())
            max_hz = float(rates.max().item())
        else:
            mean_hz = max_hz = 0.0

        # Hold phase (0.80 s .. 1.20 s) steady-state ISI CV
        hold_sp = sp[(sp >= int(0.80 * args.fs)) & (sp <= int(1.20 * args.fs))]
        if hold_sp.numel() >= 3:
            h_isis = torch.diff(hold_sp.to(torch.float32)) / float(args.fs)
            hold_cv = f"{(h_isis.std() / h_isis.mean()).item() * 100.0:5.1f}%"
        else:
            hold_cv = "   —  "

        print(
            f"  {uid + 1:3d}  {t_label:<7s}  {a_val:12.2f}  {tau_val:7.1f}  "
            f"{t_rec:8.3f}  {i_rec:9.2f}  {sp.numel():6d}  {mean_hz:8.1f}  {max_hz:7.1f}  {hold_cv}"
        )

    print(f"\nSaved run to: {out_path.resolve()}")
    print("Click 'Reload Run' in your browser viewer to inspect the spike raster and traces.")


if __name__ == "__main__":
    main()
