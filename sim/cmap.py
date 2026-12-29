"""Electrical nerve stimulation and 10 kHz waveform-level CMAP scan simulator."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import math
from pathlib import Path
import time

import torch

from .device import device_summary, get_device
from .emg import EMGConfig, ElectrodeArray, compute_muap_templates
from .io import save_run
from .muscle import MuscleFibers, build_muscle, select_display_fibers
from .nerve import MotorNerve, build_nerve
from .pool import MotorUnitPool, build_pool
from .presets import MusclePreset, get_preset
from .recording import RecordingConfig, apply_recording_layer
from .remodeling import ALSConfig, apply_als_remodeling


@dataclass(frozen=True)
class CMAPScanConfig:
    """DS5-style electrical stimulus ramp and axonal threshold parameters."""

    n_ramp_stimuli: int = 500
    n_floor_flanks: int = 20
    n_ceil_flanks: int = 20
    floor_margin_frac: float = 0.12
    ceil_margin_frac: float = 0.12
    # If set, step the current by this fraction per pulse, as the real protocol does, and place the ends of the
    # scan as an operator would: start above the point where the response stops growing (98 %) and stop once
    # nothing visible is left.
    step_frac: float | None = None
    top_room: float = 0.19  # log distance from the 98 % point up to the starting current
    bottom_room: float = 0.12  # log distance from the last visible response down to the final current
    visible_uV: float = 10.0
    max_ramp_stimuli: int = 1400
    diam_exponent: float | None = None
    dist_exponent: float | None = None
    # Axon-to-axon threshold scatter; None takes the muscle preset's value.
    nodal_scatter_cv: float | None = None
    nodal_tail: float | None = None  # 0 = bell-shaped; about 1 = most axons close together plus a few far-off ones
    nodal_clip: float | None = None  # largest log-scale deviation of any axon
    rel_spread_mean: float = 0.020
    rel_spread_cv: float = 0.20
    shared_wobble: float = 0.0  # pulse-to-pulse jitter shared by all axons, as a fraction of the current
    artifact_end_ms: float = 2.2
    baseline_noise_uV: float = 8.0
    seed: int = 42
    threshold_seed: int | None = None  # same value in two scans = every axon keeps its own threshold


def build_belly_tendon_electrodes(
    preset: MusclePreset,
    device: torch.device | str,
    g1_offset_xz_mm: tuple[float, float] = (0.0, 0.0),
    g2_offset_xz_mm: tuple[float, float] = (0.0, 0.0),
) -> ElectrodeArray:
    """Place Belly (G1) over the innervation zone and Tendon (G2) distally on the skin."""
    skin_y = preset.nerve_cfg.muscle_radius_mm + preset.fat_thickness_mm + preset.skin_thickness_mm
    positions = torch.tensor(
        [
            [preset.g1_x_mm + g1_offset_xz_mm[0], skin_y, g1_offset_xz_mm[1]],
            [preset.g2_x_mm + g2_offset_xz_mm[0], skin_y, g2_offset_xz_mm[1]],
        ],
        device=device,
        dtype=torch.float32,
    )
    return ElectrodeArray(
        positions_mm=positions,
        names=["G1 (Belly)", "G2 (Tendon)"],
        skin_y_mm=skin_y,
        electrode_radius_mm=preset.elec_radius_mm,
    )


def compute_electrical_thresholds(
    nerve: MotorNerve,
    preset: MusclePreset,
    config: CMAPScanConfig = CMAPScanConfig(),
    cathode_offset_xyz_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    thresh_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-axon electrical stimulation thresholds, gray zones, and distal latencies."""
    device = nerve.axon_paths_mm.device
    n_units = nerve.axon_diameter_um.numel()
    gen = torch.Generator(device=device)
    gen.manual_seed((config.seed if config.threshold_seed is None else config.threshold_seed) + 500)

    # Locate the trunk point closest to the stimulating cathode longitudinal position.
    stim_x = min(-5.0, max(-preset.nerve_cfg.trunk_length_mm + 3.0, preset.stim_x_mm + cathode_offset_xyz_mm[0]))
    mean_x_per_point = nerve.axon_paths_mm[:, :, 0].mean(dim=0)
    p_stim = int(torch.argmin(torch.abs(mean_x_per_point - stim_x)).item())

    pos_at_stim = nerve.axon_paths_mm[:, p_stim, :]  # (N, 3)
    nerve_center = pos_at_stim.mean(dim=0)
    cathode_depth = max(1.5, preset.cathode_depth_mm + cathode_offset_xyz_mm[1])
    cathode_pos_mm = torch.tensor(
        [
            float(nerve_center[0].item()),
            float(nerve_center[1].item()) + cathode_depth,
            float(nerve_center[2].item()) + cathode_offset_xyz_mm[2],
        ],
        device=device,
        dtype=torch.float32,
    )

    nom_cathode = torch.tensor(
        [
            float(nerve_center[0].item()),
            float(nerve_center[1].item()) + preset.cathode_depth_mm,
            float(nerve_center[2].item()),
        ],
        device=device,
        dtype=torch.float32,
    )
    d_mm = torch.linalg.norm(pos_at_stim - cathode_pos_mm.unsqueeze(0), dim=1)
    d_ref_um = float(nerve.axon_diameter_um.mean().item())
    dist_ref_mm = float(torch.linalg.norm(pos_at_stim - nom_cathode.unsqueeze(0), dim=1).mean().item())

    diam_exp = config.diam_exponent if config.diam_exponent is not None else preset.diam_exponent
    dist_exp = config.dist_exponent if config.dist_exponent is not None else preset.dist_exponent
    diam_factor = torch.pow(d_ref_um / nerve.axon_diameter_um, diam_exp)
    dist_factor = torch.pow(d_mm / max(1e-3, dist_ref_mm), dist_exp)
    nodal_cv = config.nodal_scatter_cv if config.nodal_scatter_cv is not None else preset.nodal_scatter_cv
    nodal_tail = config.nodal_tail if config.nodal_tail is not None else preset.nodal_tail
    nodal_clip = config.nodal_clip if config.nodal_clip is not None else preset.nodal_clip
    scatter = torch.randn(n_units, generator=gen, device=device, dtype=torch.float32) * nodal_cv
    if nodal_tail > 0.0:
        # Widen the scatter of a few axons at random, keeping the overall variance unchanged.
        width = nodal_tail * torch.randn(n_units, generator=gen, device=device, dtype=torch.float32)
        scatter = scatter * torch.exp(width - nodal_tail**2)
    nodal_factor = torch.exp(torch.clamp(scatter, min=-nodal_clip, max=nodal_clip))

    thresholds_mA = torch.clamp(
        preset.base_threshold_mA * thresh_scale * diam_factor * dist_factor * nodal_factor,
        min=0.5,
    )

    rel_spread = torch.clamp(
        config.rel_spread_mean
        * torch.exp(torch.randn(n_units, generator=gen, device=device, dtype=torch.float32) * config.rel_spread_cv),
        min=0.005,
        max=0.06,
    )
    devs_mA = thresholds_mA * rel_spread

    # Distal arc length from stimulation site to NMJ + NMJ & terminal arborization residual latency.
    distal_segs = torch.linalg.norm(torch.diff(nerve.axon_paths_mm[:, p_stim:, :], dim=1), dim=-1)
    distal_len_mm = distal_segs.sum(dim=1)
    distal_latency_ms = (
        distal_len_mm / nerve.conduction_vel_m_s
        + preset.nerve_cfg.nmj_delay_ms
        + preset.terminal_delay_ms
    )

    return thresholds_mA, devs_mA, distal_latency_ms, cathode_pos_mm


def build_ds5_stimuli(
    thresholds_mA: torch.Tensor,
    config: CMAPScanConfig = CMAPScanConfig(),
    unit_sizes_mV: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build floor flanks + geometric stimulus ramp + ceiling flanks (mA)."""
    device = thresholds_mA.device
    if config.step_frac is not None and unit_sizes_mV is not None:
        order = torch.argsort(thresholds_mA)
        total = torch.cumsum(unit_sizes_mV[order], dim=0)
        i_low = int((total >= min(config.visible_uV / 1000.0, 0.02 * float(total[-1].item()))).nonzero()[0].item())
        i_high = int((total >= 0.98 * total[-1]).nonzero()[0].item())
        log_high = math.log(float(thresholds_mA[order[i_high]].item())) + config.top_room
        log_low = math.log(float(thresholds_mA[order[i_low]].item())) - config.bottom_room
        n_ramp = min(config.max_ramp_stimuli, int(round((log_high - log_low) / config.step_frac)) + 1)
        steps = torch.arange(n_ramp - 1, -1, -1, device=device, dtype=torch.float32)
        ramp = torch.exp(log_high - config.step_frac * steps)
        return torch.cat(
            [ramp[:1].expand(config.n_floor_flanks), ramp, ramp[-1:].expand(config.n_ceil_flanks)]
        )
    t_min = float(thresholds_mA.min().item())
    t_max = float(thresholds_mA.max().item())

    bot_clear = (
        max(0.4, config.floor_margin_frac * t_min)
        if config.floor_margin_frac >= 0.0
        else config.floor_margin_frac * t_min
    )
    top_clear = (
        max(0.5, config.ceil_margin_frac * t_max)
        if config.ceil_margin_frac >= 0.0
        else config.ceil_margin_frac * t_max
    )
    low = max(0.1, t_min - bot_clear)
    high = max(low + 0.5, t_max + top_clear)

    parts = []
    if config.n_floor_flanks > 0:
        parts.append(torch.full((config.n_floor_flanks,), low, device=device, dtype=torch.float32))
    ramp = torch.exp(
        torch.linspace(math.log(low), math.log(high), config.n_ramp_stimuli, device=device, dtype=torch.float32)
    )
    parts.append(ramp)
    if config.n_ceil_flanks > 0:
        parts.append(torch.full((config.n_ceil_flanks,), high, device=device, dtype=torch.float32))
    return torch.cat(parts)


def compute_scan_summary_metrics(
    stim_mA: torch.Tensor,
    cmap_neg_peak_mV: torch.Tensor,
    cmap_p2p_mV: torch.Tensor,
    cmap_area_mV_ms: torch.Tensor,
    scalar_sum_mV: torch.Tensor,
    n_ceil_flanks: int = 20,
) -> dict[str, float]:
    """Compute supramaximal CMAP metrics, phase cancellation, and S5/S50/S95 thresholds."""
    n_ceil = max(1, min(n_ceil_flanks, int(cmap_neg_peak_mV.numel())))
    supramax_neg = float(cmap_neg_peak_mV[-n_ceil:].mean().item())
    supramax_p2p = float(cmap_p2p_mV[-n_ceil:].mean().item())
    supramax_area = float(cmap_area_mV_ms[-n_ceil:].mean().item())
    supramax_scalar = float(scalar_sum_mV[-n_ceil:].mean().item())
    cancel_pct = max(0.0, (1.0 - supramax_neg / max(1e-6, supramax_scalar)) * 100.0)

    def _quantile_stim(frac: float) -> float:
        if supramax_neg <= 1e-6:
            return float(stim_mA[stim_mA.numel() // 2].item())
        hits = torch.nonzero(cmap_neg_peak_mV >= frac * supramax_neg, as_tuple=False)
        if hits.numel() == 0:
            return float(stim_mA[-1].item())
        return float(stim_mA[int(hits[0].item())].item())

    return {
        "supramax_neg_peak_mV": supramax_neg,
        "supramax_p2p_mV": supramax_p2p,
        "supramax_area_mV_ms": supramax_area,
        "supramax_scalar_mV": supramax_scalar,
        "phase_cancel_pct": cancel_pct,
        "s5_mA": _quantile_stim(0.05),
        "s50_mA": _quantile_stim(0.50),
        "s95_mA": _quantile_stim(0.95),
    }


def simulate_cmap_scan(
    pool: MotorUnitPool,
    nerve: MotorNerve,
    muscle: MuscleFibers,
    preset: MusclePreset,
    fs_hz: int = 10_000,
    config: CMAPScanConfig = CMAPScanConfig(),
    recording_cfg: RecordingConfig | None = None,
    fiber_delay_ms: torch.Tensor | None = None,
    fiber_radius_mm: torch.Tensor | None = None,
    expansion_ratio: torch.Tensor | None = None,
    als_rs_boost: float | None = None,
    g1_offset_xz_mm: tuple[float, float] = (0.0, 0.0),
    g2_offset_xz_mm: tuple[float, float] = (0.0, 0.0),
    cathode_offset_xyz_mm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    sigma_r_S_m: float | None = None,
    thresh_scale: float = 1.0,
) -> dict[str, torch.Tensor | float | ElectrodeArray | dict[str, float]]:
    """Run a 10 kHz waveform-level CMAP scan with emergent axonal phase cancellation."""
    device = pool.area_cm2.device
    rec_cfg = recording_cfg if recording_cfg is not None else preset.recording_cfg
    eff_sigma_r = float(sigma_r_S_m) if sigma_r_S_m is not None else float(preset.sigma_r_S_m)
    electrodes = build_belly_tendon_electrodes(
        preset,
        device=device,
        g1_offset_xz_mm=g1_offset_xz_mm,
        g2_offset_xz_mm=g2_offset_xz_mm,
    )

    extra_dur_ms = 6.0 if (fiber_delay_ms is not None and float(fiber_delay_ms.max().item()) > 0.5) else 0.0

    t0 = time.perf_counter()
    emg_cfg = EMGConfig(
        n_electrodes=2,
        sigma_i_S_m=1.0,
        sigma_r_S_m=eff_sigma_r,
        anisotropy_ratio=5.0,
        muap_duration_ms=preset.muap_duration_ms + extra_dur_ms,
        seed=config.seed,
    )
    muaps_uV = compute_muap_templates(
        muscle,
        electrodes,
        fs_hz=fs_hz,
        config=emg_cfg,
        fiber_delay_ms=fiber_delay_ms,
        fiber_radius_mm=fiber_radius_mm,
    )
    bt_smups_mV = (muaps_uV[0] - muaps_uV[1]) / 1000.0  # (N, L_muap) in mV
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    muap_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    thresholds_mA, devs_mA, distal_latency_ms, cathode_pos_mm = compute_electrical_thresholds(
        nerve,
        preset,
        config=config,
        cathode_offset_xyz_mm=cathode_offset_xyz_mm,
        thresh_scale=thresh_scale,
    )
    if expansion_ratio is not None:
        rs_boost = als_rs_boost if als_rs_boost is not None else preset.sprout_flicker_boost
        rs_scale = 1.0 + rs_boost * torch.log(torch.clamp(expansion_ratio, min=1.0))
        devs_mA = torch.clamp(devs_mA * rs_scale, max=0.08 * thresholds_mA)
    unit_sizes_mV = torch.clamp((-bt_smups_mV).max(dim=1).values, min=0.0)
    stimuli_mA = build_ds5_stimuli(thresholds_mA, config=config, unit_sizes_mV=unit_sizes_mV)

    n_units, l_muap = bt_smups_mV.shape
    dt_ms = 1000.0 / float(fs_hz)
    stim_sample_idx = max(0, int(round(rec_cfg.pre_stim_ms / dt_ms)))
    delay_samples = torch.round(distal_latency_ms / dt_ms).to(torch.int64)
    l_cmap = stim_sample_idx + int(delay_samples.max().item()) + l_muap + 20

    shifted_smups_mV = torch.zeros((n_units, l_cmap), device=device, dtype=torch.float32)
    tau_idx = torch.arange(l_muap, device=device, dtype=torch.int64).unsqueeze(0)
    col_idx = stim_sample_idx + delay_samples.unsqueeze(1) + tau_idx
    shifted_smups_mV.scatter_(1, col_idx, bt_smups_mV)

    # Stochastic axonal recruitment across the stimulus ramp.
    gen = torch.Generator(device=device)
    gen.manual_seed(config.seed + 600)
    felt_mA = stimuli_mA
    if config.shared_wobble > 0.0:
        wobble = torch.randn(stimuli_mA.shape, generator=gen, device=device, dtype=torch.float32)
        felt_mA = stimuli_mA * (1.0 + config.shared_wobble * wobble)
    z_score = (felt_mA.unsqueeze(1) - thresholds_mA.unsqueeze(0)) / (math.sqrt(2.0) * devs_mA.unsqueeze(0))
    probs = 0.5 * (1.0 + torch.erf(z_score))
    fired_mask = (torch.rand(probs.shape, generator=gen, device=device, dtype=torch.float32) <= probs).to(torch.float32)

    cmap_time_ms = (torch.arange(l_cmap, device=device, dtype=torch.float32) - float(stim_sample_idx)) * dt_ms
    clean_waveforms_mV = fired_mask @ shifted_smups_mV

    if rec_cfg.enabled:
        cmap_waveforms_mV, rec_diag = apply_recording_layer(
            clean_waveforms_mV,
            stimuli_mA,
            cmap_time_ms,
            bt_smups_mV,
            fs_hz=fs_hz,
            config=rec_cfg,
        )
    else:
        cmap_waveforms_mV = clean_waveforms_mV
        if config.baseline_noise_uV > 0.0:
            noise_mV = (
                torch.randn(cmap_waveforms_mV.shape, generator=gen, device=device, dtype=torch.float32)
                * (config.baseline_noise_uV / 1000.0)
            )
            cmap_waveforms_mV = cmap_waveforms_mV + noise_mV
        rec_diag = {
            "pre_rms_med_uV": config.baseline_noise_uV,
            "pre_rms_p95_uV": config.baseline_noise_uV,
            "pre_p2p_med_uV": 0.0,
            "artifact_peak_mV": 0.0,
        }

    # Measure M-wave metrics using Qtrac WP1 cursor convention (keeping waveforms raw).
    post_mask = cmap_time_ms >= config.artifact_end_ms
    post_waves = cmap_waveforms_mV[:, post_mask]
    post_time_ms = cmap_time_ms[post_mask]
    min_lat_ms = float(distal_latency_ms.min().item())
    if rec_cfg.enabled:
        ref_end_ms = max(config.artifact_end_ms + 0.3, min(config.artifact_end_ms + 0.8, min_lat_ms - 0.3))
        ref_mask = (post_time_ms >= config.artifact_end_ms) & (post_time_ms <= ref_end_ms)
        if bool(ref_mask.any().item()):
            v_ref = post_waves[:, ref_mask].median(dim=1).values
            t_ref_mid = 0.5 * (config.artifact_end_ms + ref_end_ms)
            tail_tau = max(5.0, float(rec_cfg.artifact_tail_tau_ms))
            baseline_est = v_ref.unsqueeze(1) * torch.exp(
                -torch.clamp(post_time_ms - t_ref_mid, min=0.0).unsqueeze(0) / tail_tau
            )
            meas_waves = post_waves - baseline_est
        else:
            meas_waves = post_waves
    else:
        meas_waves = post_waves

    n_ceil = max(1, min(config.n_ceil_flanks, meas_waves.shape[0]))
    ceil_mean = meas_waves[-n_ceil:].mean(dim=0)
    peak_idx = int(torch.argmin(ceil_mean).item())
    t_peak_ms = float(post_time_ms[peak_idx].item())

    half_pre = 3.0 if extra_dur_ms == 0.0 else 3.5
    half_post = 4.0 if extra_dur_ms == 0.0 else 5.5
    # Qtrac WP1: measurement window begins right before M-wave onset (never pulled into the stimulus pulse);
    # baseline is the 1.0 ms (10 pts @ 10 kHz) immediately preceding the window.
    t_win_start = max(config.artifact_end_ms + 0.8, min_lat_ms - 0.35)
    t_win_end = max(t_win_start + 5.0, t_peak_ms + half_post)
    neg_win_mask = (cmap_time_ms >= t_win_start) & (cmap_time_ms <= t_win_end)
    base_win_mask = (cmap_time_ms >= max(config.artifact_end_ms - 0.2, t_win_start - 1.0)) & (cmap_time_ms < t_win_start)
    if bool(neg_win_mask.any().item()) and bool(base_win_mask.any().item()):
        wp1_base = cmap_waveforms_mV[:, base_win_mask].mean(dim=1, keepdim=True)
        wp1_neg_waves = cmap_waveforms_mV[:, neg_win_mask] - wp1_base
        # Unclamped negative peak minus 1 ms pre-window baseline (allows tiny negative floor readings like Qtrac .MEM).
        cmap_neg_peak_mV = (-wp1_neg_waves).max(dim=1).values
    else:
        fallback_mask = (
            (post_time_ms >= max(config.artifact_end_ms, t_peak_ms - half_pre))
            & (post_time_ms <= t_peak_ms + half_post)
        )
        neg_waves = meas_waves[:, fallback_mask] if bool(fallback_mask.any().item()) else meas_waves
        cmap_neg_peak_mV = (-neg_waves).max(dim=1).values

    mwave_win_mask = (
        (post_time_ms >= max(config.artifact_end_ms, t_peak_ms - 4.0))
        & (post_time_ms <= t_peak_ms + (14.0 + extra_dur_ms))
    )
    mwave_waves = meas_waves[:, mwave_win_mask] if bool(mwave_win_mask.any().item()) else meas_waves

    cmap_p2p_mV = mwave_waves.max(dim=1).values - mwave_waves.min(dim=1).values
    cmap_area_mV_ms = torch.clamp(-mwave_waves, min=0.0).sum(dim=1) * dt_ms

    smup_neg_peaks_mV = torch.clamp((-bt_smups_mV).max(dim=1).values, min=0.0)
    scalar_sum_mV = fired_mask @ smup_neg_peaks_mV

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    scan_ms = (time.perf_counter() - t1) * 1000.0

    return {
        "electrodes": electrodes,
        "cathode_pos_mm": cathode_pos_mm,
        "thresholds_mA": thresholds_mA,
        "distal_latency_ms": distal_latency_ms,
        "stimuli_mA": stimuli_mA,
        "fired_mask": fired_mask.to(torch.int32),
        "bt_smups_mV": bt_smups_mV,
        "smup_neg_peaks_mV": smup_neg_peaks_mV,
        "cmap_time_ms": cmap_time_ms,
        "cmap_waveforms_mV": cmap_waveforms_mV,
        "cmap_neg_peak_mV": cmap_neg_peak_mV,
        "cmap_p2p_mV": cmap_p2p_mV,
        "cmap_area_mV_ms": cmap_area_mV_ms,
        "scalar_sum_mV": scalar_sum_mV,
        "muap_ms": muap_ms,
        "scan_ms": scan_ms,
        "rec_diag": rec_diag,
    }


def main() -> None:
    """Run a 10 kHz waveform-level CMAP scan for APB, ADM, or TA and export to runs/latest."""
    parser = argparse.ArgumentParser(description="Simulate a waveform-level CMAP scan (APB, ADM, or TA).")
    parser.add_argument("--muscle", type=str, default="APB", help="Muscle preset: APB, ADM, or TA")
    parser.add_argument("--n-units", type=int, default=None, help="Optional motor unit count override")
    parser.add_argument("--n-stim", type=int, default=500, help="Number of ramp stimuli")
    parser.add_argument("--clean", action="store_true", help="Disable realistic recording noise/artifacts")
    parser.add_argument("--no-artifact", action="store_true", help="Keep realistic noise/AC filter without stimulus artifact")
    parser.add_argument("--als-loss", type=float, default=0.0, help="Fraction of motor units lost in ALS remodeling (0..0.98)")
    parser.add_argument("--ff-vuln", type=float, default=2.5, help="Relative vulnerability of largest FF units vs smallest S units")
    parser.add_argument("--sprout-cap", type=float, default=5.5, help="Max collateral sprouting expansion factor per surviving MU")
    parser.add_argument("--fs", type=int, default=10_000, help="Recording sampling rate (Hz)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    preset = get_preset(args.muscle)
    pool_cfg = replace(
        preset.pool_cfg,
        n_units=args.n_units if args.n_units is not None else preset.pool_cfg.n_units,
        seed=args.seed,
    )
    nerve_cfg = replace(preset.nerve_cfg, seed=args.seed)
    muscle_cfg = replace(preset.muscle_cfg, seed=args.seed)
    rec_cfg = replace(
        preset.recording_cfg,
        enabled=not args.clean,
        include_stim_artifact=not args.no_artifact,
        seed=args.seed,
    )
    preset = replace(
        preset,
        pool_cfg=pool_cfg,
        nerve_cfg=nerve_cfg,
        muscle_cfg=muscle_cfg,
        recording_cfg=rec_cfg,
    )
    scan_cfg = CMAPScanConfig(n_ramp_stimuli=args.n_stim, seed=args.seed)

    device = get_device(prefer_cuda=True)
    dev_info = device_summary(device)

    t_build0 = time.perf_counter()
    pool = build_pool(pool_cfg, device=device)
    nerve = build_nerve(pool, config=nerve_cfg)
    muscle = build_muscle(pool, nerve, nerve_cfg=nerve_cfg, config=muscle_cfg)

    remodel_stats: dict[str, object] | None = None
    fiber_delay_ms: torch.Tensor | None = None
    fiber_radius_mm: torch.Tensor | None = None
    expansion_ratio: torch.Tensor | None = None
    fiber_reinn_all: torch.Tensor | None = None

    if args.als_loss > 0.0:
        als_cfg = ALSConfig(
            loss_fraction=args.als_loss,
            ff_vulnerability=args.ff_vuln,
            max_expansion_factor=args.sprout_cap,
            seed=args.seed,
        )
        rem = apply_als_remodeling(pool, nerve, muscle, nerve_cfg=nerve_cfg, config=als_cfg)
        pool = rem.pool
        nerve = rem.nerve
        muscle = rem.muscle
        fiber_delay_ms = rem.fiber_delay_ms
        fiber_radius_mm = rem.fiber_radius_mm
        expansion_ratio = rem.expansion_ratio
        fiber_reinn_all = rem.fiber_reinnervated
        remodel_stats = rem.stats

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
    fiber_reinn_disp = fiber_reinn_all[disp_idx].contiguous() if fiber_reinn_all is not None else None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    geom_ms = (time.perf_counter() - t_build0) * 1000.0

    res = simulate_cmap_scan(
        pool,
        nerve,
        muscle,
        preset,
        fs_hz=args.fs,
        config=scan_cfg,
        recording_cfg=rec_cfg,
        fiber_delay_ms=fiber_delay_ms,
        fiber_radius_mm=fiber_radius_mm,
        expansion_ratio=expansion_ratio,
    )

    electrodes: ElectrodeArray = res["electrodes"]
    cathode_pos_mm: torch.Tensor = res["cathode_pos_mm"]
    stim_mA: torch.Tensor = res["stimuli_mA"]
    cmap_neg_peak_mV: torch.Tensor = res["cmap_neg_peak_mV"]
    cmap_p2p_mV: torch.Tensor = res["cmap_p2p_mV"]
    cmap_area_mV_ms: torch.Tensor = res["cmap_area_mV_ms"]
    scalar_sum_mV: torch.Tensor = res["scalar_sum_mV"]
    cmap_time_ms: torch.Tensor = res["cmap_time_ms"]
    cmap_waveforms_mV: torch.Tensor = res["cmap_waveforms_mV"]
    fired_mask: torch.Tensor = res["fired_mask"]
    thresholds_mA: torch.Tensor = res["thresholds_mA"]
    distal_latency_ms: torch.Tensor = res["distal_latency_ms"]
    smup_neg_peaks_uV: torch.Tensor = res["smup_neg_peaks_mV"] * 1000.0
    rec_diag: dict[str, float] = res["rec_diag"]

    metrics = compute_scan_summary_metrics(
        stim_mA,
        cmap_neg_peak_mV,
        cmap_p2p_mV,
        cmap_area_mV_ms,
        scalar_sum_mV,
        n_ceil_flanks=scan_cfg.n_ceil_flanks,
    )
    supramax_neg = metrics["supramax_neg_peak_mV"]
    supramax_p2p = metrics["supramax_p2p_mV"]
    supramax_area = metrics["supramax_area_mV_ms"]
    supramax_scalar = metrics["supramax_scalar_mV"]
    cancel_pct = metrics["phase_cancel_pct"]
    n_ceil = max(1, scan_cfg.n_ceil_flanks)
    end_tail_mV = float(cmap_waveforms_mV[-n_ceil:, -1].mean().item())
    s5_mA = metrics["s5_mA"]
    s50_mA = metrics["s50_mA"]
    s95_mA = metrics["s95_mA"]

    unit_types_spec = [
        {"id": 0, "label": "Type S", "color": "#38bdf8"},
        {"id": 1, "label": "Type FR", "color": "#34d399"},
        {"id": 2, "label": "Type FF", "color": "#f472b6"},
    ]

    total_ms = geom_ms + float(res["muap_ms"]) + float(res["scan_ms"])
    mode_tag = "Clean" if args.clean else ("Realistic (No Art)" if args.no_artifact else "Realistic Qtrac")
    als_tag = f" | ALS -{int(round(args.als_loss * 100))}%" if remodel_stats is not None else ""
    summary = {
        "muscle": preset.key,
        "full_name": preset.full_name,
        "recording_mode": mode_tag,
        "n_units": pool.n_units,
        "total_fibers": muscle.n_fibers,
        "n_stimuli": int(stim_mA.numel()),
        "supramax_neg_peak_mV": round(supramax_neg, 3),
        "supramax_p2p_mV": round(supramax_p2p, 3),
        "supramax_area_mV_ms": round(supramax_area, 2),
        "supramax_scalar_mV": round(supramax_scalar, 3),
        "phase_cancel_pct": round(cancel_pct, 2),
        "s5_mA": round(s5_mA, 2),
        "s50_mA": round(s50_mA, 2),
        "s95_mA": round(s95_mA, 2),
        "recording_diag": rec_diag,
    }
    if remodel_stats is not None:
        summary["remodeling"] = remodel_stats

    run_dir = Path("runs") / "latest"
    manifest = {
        "run_name": f"Step 7 — {preset.key} CMAP Scan [{mode_tag}{als_tag}] ({pool.n_units} MUs)",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fs_hz": args.fs,
        "duration_s": round(float(cmap_time_ms[-1].item() - cmap_time_ms[0].item()) / 1000.0, 4),
        "n_samples": int(cmap_time_ms.numel()),
        "compute_ms": round(total_ms, 2),
        "device": dev_info,
        "summary": summary,
        "cmap_scan": {
            "muscle": preset.key,
            "full_name": preset.full_name,
            "n_stimuli": int(stim_mA.numel()),
            "n_units": pool.n_units,
            "n_waveform_samples": int(cmap_time_ms.numel()),
            "pre_stim_ms": rec_cfg.pre_stim_ms,
            "artifact_end_ms": scan_cfg.artifact_end_ms,
            "recording_enabled": rec_cfg.enabled,
            "supramax_neg_peak_mV": round(supramax_neg, 3),
            "supramax_scalar_mV": round(supramax_scalar, 3),
            "phase_cancel_pct": round(cancel_pct, 2),
            "s5_mA": round(s5_mA, 2),
            "s50_mA": round(s50_mA, 2),
            "s95_mA": round(s95_mA, 2),
        },
        "scene3d": {
            "units": "mm",
            "n_units": pool.n_units,
            "n_path_points": nerve_cfg.n_path_points,
            "muscle": {
                "x_start": 0.0,
                "x_end": nerve_cfg.muscle_length_mm,
                "radius": nerve_cfg.muscle_radius_mm,
                "width_ratio": nerve_cfg.muscle_width_ratio,
                "iz_center": nerve_cfg.iz_center_mm,
            },
            "nerve": {
                "trunk_x_start": -nerve_cfg.trunk_length_mm,
                "nmj_delay_ms": nerve_cfg.nmj_delay_ms,
            },
            "fibers": {
                "n_total": muscle.n_fibers,
                "n_display": int(disp_idx.numel()),
                "wave_length_mm": 6.0,
            },
            "electrodes": {
                "n_electrodes": electrodes.positions_mm.shape[0],
                "skin_y_mm": round(electrodes.skin_y_mm, 2),
                "radius_mm": electrodes.electrode_radius_mm,
                "color_scale_uV": round(max(1.0, supramax_neg * 1000.0), 1),
            },
            "cathode": {
                "pos_mm": [round(float(v), 2) for v in cathode_pos_mm.tolist()],
                "radius_mm": 3.0,
            },
            "types": unit_types_spec,
        },
    }
    if remodel_stats is not None:
        manifest["remodeling"] = remodel_stats

    export_arrays = {
        "stim_mA": stim_mA,
        "cmap_neg_peak_mV": cmap_neg_peak_mV,
        "cmap_p2p_mV": cmap_p2p_mV,
        "cmap_area_mV_ms": cmap_area_mV_ms,
        "scalar_sum_mV": scalar_sum_mV,
        "cmap_time_ms": cmap_time_ms,
        "cmap_waveforms_mV": cmap_waveforms_mV,
        "fired_mask": fired_mask,
        "unit_thresholds_mA": thresholds_mA,
        "axon_paths": nerve.axon_paths_mm,
        "unit_type": pool.unit_type,
        "fiber_geom": fiber_geom,
        "fiber_mu": fiber_mu_disp,
        "mu_fiber_count": muscle.mu_fiber_count,
        "electrode_pos": electrodes.positions_mm,
    }
    if fiber_reinn_disp is not None:
        export_arrays["fiber_reinnervated"] = fiber_reinn_disp

    out_path = save_run(run_dir, manifest, export_arrays)

    gpu_label = dev_info.get("gpu_name", dev_info["device"])
    print(f"Muscle: {preset.full_name} [{preset.key}] ({mode_tag}{als_tag}) | Device: {gpu_label} ({dev_info['device']})")
    print(
        f"Pool: {pool.n_units} MUs | Fibers: {muscle.n_fibers:,} ({disp_idx.numel()} 3D display) | "
        f"Stimuli: {stim_mA.numel()} @ {args.fs} Hz"
    )
    if remodel_stats is not None:
        st_bt = remodel_stats["surviving_by_type"]
        print(
            f"ALS Remodeling: MUs {remodel_stats['orig_units']} -> {remodel_stats['surviving_units']} "
            f"(S:{st_bt['Type S']} FR:{st_bt['Type FR']} FF:{st_bt['Type FF']}) | "
            f"Fibers: {remodel_stats['native_fibers']:,} native + {remodel_stats['reinnervated_fibers']:,} sprouted "
            f"({remodel_stats['reinnervation_pct']}%) | Atrophied: {remodel_stats['atrophied_fibers']:,} | "
            f"Expansion: {remodel_stats['mean_expansion']}x (max {remodel_stats['max_expansion']}x) | "
            f"Mean sprout delay: {remodel_stats['mean_sprout_delay_ms']} ms"
        )
    print(
        f"Compute time ({total_ms:.1f} ms total): "
        f"geom={geom_ms:.1f}ms | muap={res['muap_ms']:.1f}ms | scan={res['scan_ms']:.1f}ms"
    )
    print(
        f"Supramaximal CMAP: neg-peak = {supramax_neg:.2f} mV | P2P = {supramax_p2p:.2f} mV | "
        f"Area = {supramax_area:.1f} mV·ms | End-of-window tail = {end_tail_mV:+.2f} mV"
    )
    print(
        f"Phase Cancellation: scalar sum = {supramax_scalar:.2f} mV -> true CMAP = {supramax_neg:.2f} mV "
        f"({cancel_pct:.1f}% cancellation)"
    )
    print(
        f"Recording Layer: Pre-stim RMS = {rec_diag['pre_rms_med_uV']:.1f} uV (p95={rec_diag['pre_rms_p95_uV']:.1f} uV) | "
        f"Pre P2P = {rec_diag['pre_p2p_med_uV']:.1f} uV | Stim Artifact Peak = {rec_diag['artifact_peak_mV']:.2f} mV"
    )
    print(
        f"Thresholds (mA): S5 = {s5_mA:.2f} | S50 = {s50_mA:.2f} | S95 = {s95_mA:.2f} | "
        f"Distal latency: {distal_latency_ms.min():.2f}–{distal_latency_ms.max():.2f} ms"
    )
    print(
        f"SMUP neg-peak (uV): mean = {smup_neg_peaks_uV.mean():.1f} | "
        f"min = {smup_neg_peaks_uV.min():.1f} | max = {smup_neg_peaks_uV.max():.1f}"
    )
    print(f"Saved run to: {out_path.resolve()}")
    print("Click 'Reload Run' in your browser viewer to inspect the realistic waveforms!")


if __name__ == "__main__":
    main()
