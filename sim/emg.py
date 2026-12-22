"""Surface EMG volume conduction (Plonsey axial-dipole Rosenfalck) and 10 kHz synthesis."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F
import warp as wp

from .device import device_summary, get_device
from .io import save_run
from .motoneuron import _warp_device_for, make_trapezoid_current, simulate_soma
from .muscle import MuscleConfig, MuscleFibers, build_muscle, select_display_fibers
from .nerve import NerveConfig, build_nerve, propagate_spikes
from .pool import PoolConfig, build_pool, simulate_pool


@dataclass(frozen=True)
class EMGConfig:
    """Volume conduction and surface electrode array configuration."""

    n_electrodes: int = 8
    elec_x_start_mm: float = 35.0
    elec_spacing_mm: float = 10.0
    elec_z_mm: float = 0.0
    elec_radius_mm: float = 2.5
    fat_thickness_mm: float = 3.5
    skin_thickness_mm: float = 1.5
    sigma_i_S_m: float = 1.0
    sigma_r_S_m: float = 0.1
    anisotropy_ratio: float = 5.0
    muap_duration_ms: float = 40.0
    quad_dz_mm: float = 0.5
    quad_z_max_mm: float = 18.0
    noise_uV: float = 5.0
    seed: int = 42


@dataclass(frozen=True)
class ElectrodeArray:
    """3D geometry of surface EMG electrodes resting on the skin layer."""

    positions_mm: torch.Tensor
    names: list[str]
    skin_y_mm: float
    electrode_radius_mm: float


def build_electrode_array(
    nerve_cfg: NerveConfig = NerveConfig(),
    config: EMGConfig = EMGConfig(),
    device: torch.device | str = "cpu",
) -> ElectrodeArray:
    """Place a linear array of E circular surface electrodes over the muscle belly."""
    skin_y_mm = nerve_cfg.muscle_radius_mm + config.fat_thickness_mm + config.skin_thickness_mm
    x_pos = (
        config.elec_x_start_mm
        + torch.arange(config.n_electrodes, device=device, dtype=torch.float32) * config.elec_spacing_mm
    )
    y_pos = torch.full_like(x_pos, skin_y_mm)
    z_pos = torch.full_like(x_pos, config.elec_z_mm)
    positions_mm = torch.stack([x_pos, y_pos, z_pos], dim=1).contiguous()
    names = [f"E{i + 1}" for i in range(config.n_electrodes)]
    return ElectrodeArray(
        positions_mm=positions_mm,
        names=names,
        skin_y_mm=skin_y_mm,
        electrode_radius_mm=config.elec_radius_mm,
    )


@wp.kernel
def compute_muap_templates_kernel(
    elec_pos: wp.array2d(dtype=float),
    fiber_mu: wp.array(dtype=int),
    x_start: wp.array(dtype=float),
    x_end: wp.array(dtype=float),
    x_iz: wp.array(dtype=float),
    y_arr: wp.array(dtype=float),
    z_arr: wp.array(dtype=float),
    cv_arr: wp.array(dtype=float),
    radius_arr: wp.array(dtype=float),
    fiber_delay_ms: wp.array(dtype=float),
    z_q: wp.array(dtype=float),
    dpsi_dz_q: wp.array(dtype=float),
    sigma_i: float,
    sigma_r: float,
    k_aniso: float,
    dz_mm: float,
    dt_ms: float,
    n_units: int,
    n_muap_samples: int,
    n_quad: int,
    muap_uV: wp.array2d(dtype=float),
):
    """Evaluate Plonsey axial-dipole surface potential for all (electrode, fiber) pairs."""
    e, f = wp.tid()

    xe = elec_pos[e, 0]
    ye = elec_pos[e, 1]
    ze = elec_pos[e, 2]

    mu = fiber_mu[f]
    xs = x_start[f]
    x_e_end = x_end[f]
    xiz = x_iz[f]
    yf = y_arr[f]
    zf = z_arr[f]
    cv = cv_arr[f]
    af = radius_arr[f]
    delay_ms = fiber_delay_ms[f]

    dy = ye - yf
    dz = ze - zf
    r_perp2 = k_aniso * (dy * dy + dz * dz)
    prefactor_uV = (sigma_i * af * af / (2.0 * sigma_r)) * 1000.0 * dz_mm
    row = e * n_units + mu

    for tau_idx in range(n_muap_samples):
        eff_tau_ms = float(tau_idx) * dt_ms - delay_ms
        if eff_tau_ms < 0.0:
            continue
        dist_front = cv * eff_tau_ms
        acc = float(0.0)
        for q in range(n_quad):
            zq = z_q[q]
            w = dpsi_dz_q[q]

            xd = xiz + dist_front - zq
            if xd >= xiz and xd <= x_e_end:
                dx = xe - xd
                inv_r = 1.0 / wp.sqrt(dx * dx + r_perp2)
                acc = acc + w * dx * inv_r * inv_r * inv_r

            xp = xiz - dist_front + zq
            if xp >= xs and xp <= xiz:
                dx = xe - xp
                inv_r = 1.0 / wp.sqrt(dx * dx + r_perp2)
                acc = acc - w * dx * inv_r * inv_r * inv_r

        wp.atomic_add(muap_uV, row, tau_idx, prefactor_uV * acc)


@wp.kernel
def superpose_muaps_kernel(
    spike_unit: wp.array(dtype=int),
    nmj_sample: wp.array(dtype=int),
    muap_uV: wp.array2d(dtype=float),
    n_units: int,
    n_muap_samples: int,
    n_samples: int,
    emg_uV: wp.array2d(dtype=float),
):
    """Superpose MUAP templates onto each surface electrode at every NMJ firing sample."""
    e, k = wp.tid()
    s0 = nmj_sample[k]
    if s0 < 0 or s0 >= n_samples:
        return

    u = spike_unit[k]
    row = e * n_units + u
    max_tau = wp.min(n_muap_samples, n_samples - s0)
    for tau in range(max_tau):
        wp.atomic_add(emg_uV, e, s0 + tau, muap_uV[row, tau])


def _circular_disk_quadrature(
    positions_mm: torch.Tensor,
    radius_mm: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a degree-5 exact 7-point circular disk quadrature on the skin plane (x, z).

    Returns:
        sub_positions_mm: shape (E * K, 3) sub-electrode coordinates on y = skin_y.
        weights: shape (K,) quadrature weights summing to 1.0.
    """
    device = positions_mm.device
    dtype = positions_mm.dtype
    r = float(radius_mm)
    if r <= 1e-4:
        return positions_mm.contiguous(), torch.ones((1,), device=device, dtype=dtype)

    # Radon / Albrecht-Collatz degree-5 exact rule on disk of radius R:
    # center weight 1/4 + 6 hexagonal vertices at R * sqrt(2/3) with weight 1/8 each.
    r_ring = r * math.sqrt(2.0 / 3.0)
    offsets = [[0.0, 0.0, 0.0]]
    weights_list = [0.25]
    for k in range(6):
        ang = k * (math.pi / 3.0)
        offsets.append([r_ring * math.cos(ang), 0.0, r_ring * math.sin(ang)])
        weights_list.append(0.125)

    off_t = torch.tensor(offsets, device=device, dtype=dtype)  # (7, 3)
    w_t = torch.tensor(weights_list, device=device, dtype=dtype)  # (7,)
    # (E, 1, 3) + (1, 7, 3) -> (E * 7, 3)
    sub_pos = (positions_mm.unsqueeze(1) + off_t.unsqueeze(0)).reshape(-1, 3).contiguous()
    return sub_pos, w_t


def compute_muap_templates(
    muscle: MuscleFibers,
    electrodes: ElectrodeArray,
    fs_hz: int = 10_000,
    config: EMGConfig = EMGConfig(),
    fiber_delay_ms: torch.Tensor | None = None,
    fiber_radius_mm: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute surface MUAP templates of shape (E, N, L) in uV on GPU or CPU.

    Spatially integrates over each circular electrode's skin footprint (electrode_radius_mm)
    using a degree-5 exact 7-point disk quadrature rule.
    """
    device = muscle.fiber_mu.device
    n_electrodes = electrodes.positions_mm.shape[0]
    n_units = muscle.mu_fiber_count.numel()
    n_fibers = muscle.n_fibers
    dt_ms = 1000.0 / float(fs_hz)
    n_muap_samples = max(1, int(round(config.muap_duration_ms / dt_ms)))

    sub_elec_pos, disk_weights = _circular_disk_quadrature(
        electrodes.positions_mm.contiguous(),
        radius_mm=electrodes.electrode_radius_mm,
    )
    n_disk = int(disk_weights.numel())
    n_sub_elec = n_electrodes * n_disk

    # Midpoint quadrature along active Rosenfalck support z in [0, quad_z_max_mm].
    dz = config.quad_dz_mm
    z_q = torch.arange(0.5 * dz, config.quad_z_max_mm, dz, device=device, dtype=torch.float32)
    dpsi_dz_q = 96.0 * (z_q * z_q) * (3.0 - z_q) * torch.exp(-z_q)

    if fiber_radius_mm is None:
        radius_mm = torch.clamp(0.015 + 0.0035 * muscle.cv_m_s, min=0.018, max=0.040).contiguous()
    else:
        radius_mm = fiber_radius_mm.to(device=device, dtype=torch.float32).contiguous()

    if fiber_delay_ms is None:
        delay_arr = torch.zeros(n_fibers, device=device, dtype=torch.float32)
    else:
        delay_arr = fiber_delay_ms.to(device=device, dtype=torch.float32).contiguous()

    muap_flat = torch.zeros((n_sub_elec * n_units, n_muap_samples), device=device, dtype=torch.float32)

    wp.init()
    wp_dev = _warp_device_for(device)
    wp.launch(
        kernel=compute_muap_templates_kernel,
        dim=(n_sub_elec, n_fibers),
        inputs=[
            wp.from_torch(sub_elec_pos),
            wp.from_torch(muscle.fiber_mu.to(torch.int32).contiguous()),
            wp.from_torch(muscle.x_start_mm.contiguous()),
            wp.from_torch(muscle.x_end_mm.contiguous()),
            wp.from_torch(muscle.x_iz_mm.contiguous()),
            wp.from_torch(muscle.y_mm.contiguous()),
            wp.from_torch(muscle.z_mm.contiguous()),
            wp.from_torch(muscle.cv_m_s.contiguous()),
            wp.from_torch(radius_mm),
            wp.from_torch(delay_arr),
            wp.from_torch(z_q.contiguous()),
            wp.from_torch(dpsi_dz_q.contiguous()),
            float(config.sigma_i_S_m),
            float(config.sigma_r_S_m),
            float(config.anisotropy_ratio),
            float(dz),
            float(dt_ms),
            int(n_units),
            int(n_muap_samples),
            int(z_q.numel()),
        ],
        outputs=[wp.from_torch(muap_flat)],
        device=wp_dev,
    )
    wp.synchronize_device(wp_dev)

    muap_sub = muap_flat.view(n_electrodes, n_disk, n_units, n_muap_samples)
    if n_disk == 1:
        return muap_sub.squeeze(1)
    return (muap_sub * disk_weights.view(1, n_disk, 1, 1)).sum(dim=1)


def synthesize_surface_emg(
    spike_unit: torch.Tensor,
    nmj_sample: torch.Tensor,
    muap_uV: torch.Tensor,
    n_samples: int,
    config: EMGConfig = EMGConfig(),
) -> torch.Tensor:
    """Superpose all motor unit firings into monopolar surface EMG (E, T) in uV."""
    n_electrodes, n_units, n_muap_samples = muap_uV.shape
    device = muap_uV.device
    emg_uV = torch.zeros((n_electrodes, n_samples), device=device, dtype=torch.float32)

    n_spikes = int(spike_unit.numel())
    if n_spikes > 0:
        wp.init()
        wp_dev = _warp_device_for(device)
        muap_flat = muap_uV.reshape(n_electrodes * n_units, n_muap_samples).contiguous()
        wp.launch(
            kernel=superpose_muaps_kernel,
            dim=(n_electrodes, n_spikes),
            inputs=[
                wp.from_torch(spike_unit.to(torch.int32).contiguous()),
                wp.from_torch(nmj_sample.to(torch.int32).contiguous()),
                wp.from_torch(muap_flat),
                int(n_units),
                int(n_muap_samples),
                int(n_samples),
            ],
            outputs=[wp.from_torch(emg_uV)],
            device=wp_dev,
        )
        wp.synchronize_device(wp_dev)

    if config.noise_uV > 0.0:
        gen = torch.Generator(device=device)
        gen.manual_seed(config.seed + 300)
        emg_uV = emg_uV + torch.randn((n_electrodes, n_samples), generator=gen, device=device, dtype=torch.float32) * config.noise_uV

    return emg_uV


def compute_rms_envelope(
    signal_uV: torch.Tensor,
    fs_hz: int,
    window_ms: float = 50.0,
) -> torch.Tensor:
    """Compute moving RMS amplitude envelope (uV) over a symmetric box window."""
    win_len = max(3, int(round(window_ms * float(fs_hz) / 1000.0)) | 1)
    win = torch.full((1, 1, win_len), 1.0 / float(win_len), device=signal_uV.device, dtype=torch.float32)
    sq = (signal_uV * signal_uV).view(1, 1, -1)
    mean_sq = F.conv1d(sq, win, padding=win_len // 2).view(-1)
    return torch.sqrt(torch.clamp(mean_sq, min=0.0))


def compute_spectral_stats(
    signal_uV: torch.Tensor,
    fs_hz: int,
    f_min_hz: float = 10.0,
    f_max_hz: float = 500.0,
) -> dict[str, float]:
    """Compute RMS, peak-to-peak, median frequency (MDF), and mean frequency (MNF)."""
    sig = signal_uV.to(torch.float32)
    sig_zm = sig - sig.mean()
    rms_uV = float(torch.sqrt(torch.mean(sig_zm * sig_zm)).item())
    p2p_uV = float((sig.max() - sig.min()).item())

    n = sig_zm.numel()
    if n < 8:
        return {"rms_uV": rms_uV, "p2p_uV": p2p_uV, "mdf_hz": 0.0, "mnf_hz": 0.0}

    win = torch.hann_window(n, periodic=False, device=sig.device, dtype=torch.float32)
    spec = torch.fft.rfft(sig_zm * win)
    freqs = torch.fft.rfftfreq(n, d=1.0 / float(fs_hz)).to(sig.device)
    band = (freqs >= f_min_hz) & (freqs <= f_max_hz)

    f_band = freqs[band]
    power = (spec.real[band] ** 2) + (spec.imag[band] ** 2)
    total_p = float(power.sum().item())
    if total_p <= 1e-12:
        return {"rms_uV": rms_uV, "p2p_uV": p2p_uV, "mdf_hz": 0.0, "mnf_hz": 0.0}

    mnf_hz = float((f_band * power).sum().item() / total_p)
    cdf = torch.cumsum(power, dim=0) / total_p
    mdf_idx = int(torch.searchsorted(cdf, torch.tensor(0.5, device=sig.device)).clamp(max=f_band.numel() - 1).item())
    mdf_hz = float(f_band[mdf_idx].item())
    return {"rms_uV": rms_uV, "p2p_uV": p2p_uV, "mdf_hz": mdf_hz, "mnf_hz": mnf_hz}


def main() -> None:
    """Run full Steps 1 -> 5 surface EMG pipeline at 10 kHz and export to runs/latest."""
    parser = argparse.ArgumentParser(description="Simulate motor unit pool, nerve, muscle fibers, and surface EMG.")
    parser.add_argument("--n-units", type=int, default=120, help="Number of motor units")
    parser.add_argument("--peak-nA", type=float, default=26.0, help="Peak common synaptic drive (nA)")
    parser.add_argument("--duration", type=float, default=2.0, help="Simulation duration (s)")
    parser.add_argument("--noise", type=float, default=1.2, help="OU synaptic noise std (nA)")
    parser.add_argument("--trunk-mm", type=float, default=360.0, help="Nerve trunk length (mm)")
    parser.add_argument("--fat-mm", type=float, default=3.5, help="Subcutaneous fat thickness (mm)")
    parser.add_argument("--emg-noise-uV", type=float, default=5.0, help="Electrode noise RMS (uV)")
    parser.add_argument("--fs", type=int, default=10_000, help="Recording sampling rate (Hz)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    device = get_device(prefer_cuda=True)
    dev_info = device_summary(device)

    pool_cfg = PoolConfig(n_units=args.n_units, noise_std_nA=args.noise, seed=args.seed)
    nerve_cfg = NerveConfig(trunk_length_mm=args.trunk_mm, seed=args.seed)
    muscle_cfg = MuscleConfig(seed=args.seed)
    emg_cfg = EMGConfig(fat_thickness_mm=args.fat_mm, noise_uV=args.emg_noise_uV, seed=args.seed)

    pool = build_pool(pool_cfg, device=device)
    nerve = build_nerve(pool, config=nerve_cfg)
    electrodes = build_electrode_array(nerve_cfg=nerve_cfg, config=emg_cfg, device=device)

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

    # Warm up Warp CUDA kernels before timing.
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
        I_common, pool, fs_hz=args.fs, substeps=2, config=pool_cfg
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    soma_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    nmj_sample, _ = propagate_spikes(
        spike_unit, spike_sample, nerve, fs_hz=args.fs, n_samples=t_s.numel(), config=nerve_cfg
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    nerve_ms = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    muscle = build_muscle(pool, nerve, nerve_cfg=nerve_cfg, config=muscle_cfg)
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

    t3 = time.perf_counter()
    muap_uV = compute_muap_templates(muscle, electrodes, fs_hz=args.fs, config=emg_cfg)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    muap_ms = (time.perf_counter() - t3) * 1000.0

    t4 = time.perf_counter()
    emg_mono_uV = synthesize_surface_emg(
        spike_unit, nmj_sample, muap_uV, n_samples=t_s.numel(), config=emg_cfg
    )
    bipolar_distal = emg_mono_uV[6] - emg_mono_uV[5]   # E7 - E6 (x = 95 / 85 mm)
    bipolar_prox = emg_mono_uV[1] - emg_mono_uV[0]     # E2 - E1 (x = 45 / 35 mm)
    mono_iz = emg_mono_uV[3]                           # E4 (x = 65 mm)
    rms_env = compute_rms_envelope(bipolar_distal, fs_hz=args.fs, window_ms=50.0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    synth_ms = (time.perf_counter() - t4) * 1000.0

    signals = torch.stack([I_common, bipolar_distal, bipolar_prox, mono_iz, rms_env], dim=0)

    dist_lim = max(100.0, float(bipolar_distal.abs().max().item()) * 1.15)
    prox_lim = max(100.0, float(bipolar_prox.abs().max().item()) * 1.15)
    mono_lim = max(100.0, float(mono_iz.abs().max().item()) * 1.15)
    rms_max = float(rms_env.max().item())
    color_scale_uV = max(50.0, float(torch.quantile(emg_mono_uV.abs().flatten(), 0.99).item()))

    hold_start = int(0.80 * args.fs)
    hold_end = min(t_s.numel(), int(1.20 * args.fs))
    stats_dist_hold = compute_spectral_stats(bipolar_distal[hold_start:hold_end], fs_hz=args.fs)
    stats_prox_hold = compute_spectral_stats(bipolar_prox[hold_start:hold_end], fs_hz=args.fs)
    stats_mono_hold = compute_spectral_stats(mono_iz[hold_start:hold_end], fs_hz=args.fs)
    stats_dist_full = compute_spectral_stats(bipolar_distal, fs_hz=args.fs)

    bipolar_muaps = muap_uV[6] - muap_uV[5]  # (N, L)
    muap_p2p = bipolar_muaps.max(dim=1).values - bipolar_muaps.min(dim=1).values

    unit_types_spec = [
        {"id": 0, "label": "Type S", "color": "#38bdf8"},
        {"id": 1, "label": "Type FR", "color": "#34d399"},
        {"id": 2, "label": "Type FF", "color": "#f472b6"},
    ]

    total_ms = soma_ms + nerve_ms + muscle_ms + muap_ms + synth_ms
    summary = {
        "n_units": pool.n_units,
        "total_fibers": muscle.n_fibers,
        "n_electrodes": electrodes.positions_mm.shape[0],
        "distal_bipolar_hold_rms_uV": round(stats_dist_hold["rms_uV"], 1),
        "distal_bipolar_hold_mdf_hz": round(stats_dist_hold["mdf_hz"], 1),
        "distal_bipolar_full_p2p_uV": round(stats_dist_full["p2p_uV"], 1),
        "compute_ms": round(total_ms, 2),
    }

    run_dir = Path("runs") / "latest"
    manifest = {
        "run_name": f"Step 5 — Surface EMG ({pool.n_units} MUs, {muscle.n_fibers:,} Fibers, 8 Electrodes)",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fs_hz": args.fs,
        "duration_s": args.duration,
        "n_samples": int(t_s.numel()),
        "compute_ms": round(total_ms, 3),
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
            "electrodes": {
                "n_electrodes": electrodes.positions_mm.shape[0],
                "skin_y_mm": round(electrodes.skin_y_mm, 2),
                "radius_mm": electrodes.electrode_radius_mm,
                "color_scale_uV": round(color_scale_uV, 2),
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
                "name": "sEMG Bipolar Distal (E7 − E6)",
                "unit": "µV",
                "color": "#38bdf8",
                "ylim": [round(-dist_lim, 1), round(dist_lim, 1)],
            },
            {
                "name": "sEMG Bipolar Proximal (E2 − E1)",
                "unit": "µV",
                "color": "#34d399",
                "ylim": [round(-prox_lim, 1), round(prox_lim, 1)],
            },
            {
                "name": "sEMG Monopolar Near IZ (E4)",
                "unit": "µV",
                "color": "#f472b6",
                "ylim": [round(-mono_lim, 1), round(mono_lim, 1)],
            },
            {
                "name": "sEMG Envelope (Distal RMS, 50 ms)",
                "unit": "µV",
                "color": "#a78bfa",
                "ylim": [0.0, round(max(50.0, rms_max * 1.2), 1)],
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
            "electrode_pos": electrodes.positions_mm,
            "emg_mono": emg_mono_uV,
        },
    )

    gpu_label = dev_info.get("gpu_name", dev_info["device"])
    print(f"Device: {gpu_label} ({dev_info['device']})")
    print(
        f"Compute time ({total_ms:.1f} ms total): "
        f"soma={soma_ms:.1f}ms | nerve={nerve_ms:.1f}ms | muscle={muscle_ms:.1f}ms | "
        f"muap={muap_ms:.1f}ms | synth={synth_ms:.1f}ms"
    )
    print("\nSurface EMG Hold-Phase Diagnostics (0.80–1.20 s):")
    print("  Channel                    RMS (uV)   P2P (uV)   MDF (Hz)   MNF (Hz)")
    for label, st in [
        ("Bipolar Distal (E7-E6)", stats_dist_hold),
        ("Bipolar Proximal (E2-E1)", stats_prox_hold),
        ("Monopolar Near IZ (E4)", stats_mono_hold),
    ]:
        print(
            f"  {label:<25s}  {st['rms_uV']:8.1f}  {st['p2p_uV']:9.1f}  "
            f"{st['mdf_hz']:8.1f}  {st['mnf_hz']:8.1f}"
        )

    i_mid = pool.n_units // 2
    i_last = pool.n_units - 1
    print(
        f"\nRepresentative Bipolar MUAP P2P (E7-E6): "
        f"MU#1 (S) = {muap_p2p[0]:.1f} uV | "
        f"MU#{i_mid + 1} (FR) = {muap_p2p[i_mid]:.1f} uV | "
        f"MU#{i_last + 1} (FF) = {muap_p2p[i_last]:.1f} uV"
    )
    print(f"Saved run to: {out_path.resolve()}")
    print("Hard-refresh your browser (Ctrl+Shift+R) or click 'Reload Run' to explore the 3D sEMG array!")


if __name__ == "__main__":
    main()
