"""GPU batch dataset generator for waveform-level CMAP scans and Visit-1/2 retest pairs."""

from __future__ import annotations

import argparse
import gc
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .cmap import CMAPScanConfig, compute_scan_summary_metrics, simulate_cmap_scan
from .device import device_summary, get_device, gpu_mem_mb, host_available_mb, host_rss_mb
from .muscle import build_muscle
from .nerve import build_nerve
from .pool import build_pool
from .presets import MusclePreset, get_preset
from .remodeling import ALSConfig, apply_als_remodeling
from .retest import RetestPerturbationConfig, simulate_retest_pair

MUSCLE_ID_MAP: dict[str, int] = {"APB": 0, "ADM": 1, "TA": 2}
# Tuned to real APB scans, for (healthy, unit loss): background muscle activity and noise carried by the response.
BG_EMG_SCALE: dict[str, tuple[float, float]] = {"APB": (0.25, 0.50)}
EVOKED_NOISE_SCALE: dict[str, tuple[float, float]] = {"APB": (1.0, 1.3)}


@dataclass(frozen=True)
class ThresholdVariety:
    """How stimulation thresholds differ between people, fitted to the climb of real scans."""

    current_scale: float = 1.0
    current_log_sd: float = 0.36
    nerve_radius_scale: float = 1.0
    nerve_radius_log_sd: float = 0.30
    max_fascicles: int = 3
    nodal_scatter_cv: float = 0.095
    nodal_scatter_log_sd: float = 0.30
    nodal_tail: float = 1.0
    nodal_clip: float = 0.6
    rel_spread_scale: float = 0.78  # gives a typical gray zone of 1.36 % of threshold


# (healthy, unit loss). Muscles not listed keep the generic ranges below.
THRESHOLD_VARIETY: dict[str, tuple[ThresholdVariety, ThresholdVariety]] = {
    "APB": (
        ThresholdVariety(),
        ThresholdVariety(
            current_scale=1.2,
            current_log_sd=0.44,
            nerve_radius_scale=1.2,
            nodal_scatter_cv=0.105,
            nodal_scatter_log_sd=0.50,
            nodal_tail=0.75,
            nodal_clip=0.9,
            rel_spread_scale=0.78,
        ),
    ),
}


@dataclass(frozen=True)
class HeightVariety:
    """How much body build and electrode contact differ between people; this sets the spread of CMAP heights."""

    muscle_radius_range: tuple[float, float] = (0.80, 1.35)
    fibers_log_sd: float = 0.28
    sigma_r_log_sd: float = 0.48
    fat_range: tuple[float, float] = (0.60, 2.10)


WIDE_VARIETY = HeightVariety()  # training data: deliberately broader than any real group of people
CLINIC_VARIETY = HeightVariety(  # fitted to real APB scans
    muscle_radius_range=(0.90, 1.15), fibers_log_sd=0.12, sigma_r_log_sd=0.14, fat_range=(0.80, 1.50)
)
# What differs between two visits, estimated from 143 real APB pairs (December 2026). The shift along the fibers
# (90 % range 3.6 to 4.8 mm) is what makes MUNE, flicker and peak change together. The small gray-zone change stands
# for a second cause the data cannot name: a shared wobble of about 0.25 % fits equally well.
RETEST_OVERRIDES: dict[str, dict[str, float]] = {
    "APB": dict(
        g1_dx_mm=4.5,
        g1_dz_mm=1.6,
        sigma_r_log_sd=0.04,
        gray_zone_log_sd=0.10,
        cathode_dx_mm=4.0,
        cathode_dy_mm=0.75,
        cathode_dz_mm=1.6,
    )
}


def _sample_clinic_units(rng: np.random.Generator, als: bool) -> tuple[int, float]:
    """Return (original unit count, fraction lost) for a person from a realistic clinic."""
    n_healthy = int(np.clip(round(float(rng.normal(145.0, 29.0))), 75, 240))
    if not als:
        return n_healthy, 0.0
    if float(rng.random()) < 0.35:
        n_left = math.exp(float(rng.uniform(math.log(2.0), math.log(100.0))))
    else:
        n_left = float(rng.uniform(2.0, 100.0))
    n_left = int(np.clip(round(n_left), 1, n_healthy - 1))
    return n_healthy, float(np.clip(1.0 - n_left / n_healthy, 0.01, 0.996))
MUSCLE_MUNE_MAX_DEFAULT: dict[str, int] = {"APB": 250, "ADM": 250, "TA": 400}


def _scan_calib_diagnostics(
    stim_mA: torch.Tensor,
    resp_mV: torch.Tensor,
    metrics: dict[str, float],
    n_floor: int,
    n_ceil: int,
) -> tuple[float, float, float]:
    """Compute (S95 - S5) / S50 relative climb width, top/foot SD ratio, and foot SD (mV)."""
    s50 = max(1e-4, float(metrics["s50_mA"]))
    rel_width = max(0.0, (float(metrics["s95_mA"]) - float(metrics["s5_mA"])) / s50)

    nf = max(2, min(n_floor, int(resp_mV.numel() // 4)))
    nc = max(2, min(n_ceil, int(resp_mV.numel() // 4)))
    foot_sd = float(resp_mV[:nf].std(unbiased=True).item())
    top_sd = float(resp_mV[-nc:].std(unbiased=True).item())
    if foot_sd <= 1e-6:
        top_foot_ratio = 20.0 if top_sd > 1e-5 else 1.0
    else:
        top_foot_ratio = min(50.0, top_sd / foot_sd)
    return rel_width, top_foot_ratio, max(1e-6, foot_sd)


def _smup_observable_counts(smups_mV: torch.Tensor) -> tuple[float, int, int, int]:
    """Compute scale-invariant observable unit counts (n_eff, n_95, n_90) and >15 uV count."""
    a = torch.clamp(smups_mV.detach().float(), min=0.0)
    if a.numel() == 0:
        return 1.0, 1, 1, 0
    s = float(a.sum().item())
    if s <= 1e-12:
        return 1.0, 1, 1, 0
    n_eff = max(1.0, (s * s) / max(float((a * a).sum().item()), 1e-12))
    desc = torch.sort(a, descending=True).values
    cum = torch.cumsum(desc, dim=0) / s
    n_95 = min(int(a.numel()), int(torch.searchsorted(cum, torch.tensor(0.95, device=a.device)).item()) + 1)
    n_90 = min(int(a.numel()), int(torch.searchsorted(cum, torch.tensor(0.90, device=a.device)).item()) + 1)
    n_above_15uV = int((a >= 0.015).sum().item())
    return n_eff, n_95, n_90, n_above_15uV


def _sample_protocol_cfg(
    base: MusclePreset,
    rng: np.random.Generator,
    n_ramp_stimuli: int,
    vary_protocol: bool,
    seed: int,
    dist_exponent: float,
    rel_spread_mean: float,
    nodal_scatter_cv: float = 0.08,
    real_protocol: bool = False,
    unit_loss: bool = False,
) -> CMAPScanConfig:
    """Sample a DS5 stimulus protocol (independently per visit when varied or real)."""
    if real_protocol:
        # 0.2 % steps from the top down, about 23 constant pulses at the top and none at the bottom.
        few_at_top = float(rng.random()) < (0.30 if unit_loss else 0.05)
        top, top_sd, bottom, bottom_sd = (0.16, 1.2, 0.15, 0.55) if unit_loss else (0.19, 0.9, 0.12, 0.60)
        return CMAPScanConfig(
            n_floor_flanks=0,
            n_ceil_flanks=1 if few_at_top else 22,
            step_frac=0.002,
            top_room=float(np.clip(top * math.exp(float(rng.normal(0.0, top_sd))), 0.01, 1.0)),
            bottom_room=float(np.clip(bottom * math.exp(float(rng.normal(0.0, bottom_sd))), 0.05, 1.0)),
            dist_exponent=dist_exponent,
            diam_exponent=base.diam_exponent,
            nodal_scatter_cv=nodal_scatter_cv,
            rel_spread_mean=rel_spread_mean,
            seed=seed,
        )
    if vary_protocol:
        n_ramp = int(rng.integers(240, 761))
        n_floor = int(rng.integers(3, 8)) if float(rng.random()) < 0.08 else int(rng.integers(10, 61))
        n_ceil = int(rng.integers(3, 8)) if float(rng.random()) < 0.08 else int(rng.integers(10, 61))
        floor_margin = float(rng.uniform(-0.05, 0.02)) if float(rng.random()) < 0.06 else float(rng.uniform(0.08, 0.22))
        ceil_margin = float(rng.uniform(-0.05, 0.02)) if float(rng.random()) < 0.06 else float(rng.uniform(0.08, 0.22))
    else:
        n_ramp = n_ramp_stimuli
        n_floor = 20
        n_ceil = 20
        floor_margin = 0.12
        ceil_margin = 0.12

    return CMAPScanConfig(
        n_ramp_stimuli=n_ramp,
        n_floor_flanks=n_floor,
        n_ceil_flanks=n_ceil,
        floor_margin_frac=floor_margin,
        ceil_margin_frac=ceil_margin,
        dist_exponent=dist_exponent,
        diam_exponent=base.diam_exponent,
        nodal_scatter_cv=nodal_scatter_cv,
        rel_spread_mean=rel_spread_mean,
        seed=seed,
    )


def sample_subject_config(
    muscle_key: str,
    rng: np.random.Generator,
    n_ramp_stimuli: int = 500,
    mune_min: int = 1,
    mune_max: int | None = None,
    vary_protocol: bool = False,
    clean: bool = False,
    no_artifact: bool = False,
    clinic_group: str | None = None,
    real_protocol: bool = False,
) -> tuple[MusclePreset, ALSConfig | None, CMAPScanConfig, CMAPScanConfig]:
    """Sample a biologically diverse neuromuscular subject with peak/SNR decorrelation.

    clinic_group "HC" or "ALS" draws a person from a realistic clinic instead of the broad training mix.
    """
    variety = CLINIC_VARIETY if clinic_group else WIDE_VARIETY
    base = get_preset(muscle_key)
    subj_seed = int(rng.integers(1, 2**31 - 1))

    lo_m = max(1, int(mune_min))
    default_hi = MUSCLE_MUNE_MAX_DEFAULT.get(base.key, 250)
    hi_m = max(lo_m, int(mune_max) if mune_max is not None else default_hi)
    if rng.random() < 0.50:
        target_mune = int(np.clip(round(math.exp(float(rng.uniform(math.log(lo_m), math.log(hi_m))))), lo_m, hi_m))
    else:
        target_mune = int(rng.integers(lo_m, hi_m + 1))

    if clinic_group:
        n_healthy, loss_fraction = _sample_clinic_units(rng, als=clinic_group == "ALS")
    elif target_mune >= 100 and float(rng.random()) < 0.85:
        n_healthy = target_mune
        loss_fraction = 0.0
    elif 70 <= target_mune < 100 and float(rng.random()) < 0.25:
        # Lower-normal healthy APB/hand pools exist down to ~70-99 units without neurogenic remodeling.
        n_healthy = target_mune
        loss_fraction = 0.0
    elif target_mune >= 100:
        loss_fraction = float(rng.uniform(0.05, 0.28))
        n_healthy = min(max(300, hi_m + 40), max(target_mune + 1, int(round(target_mune / (1.0 - loss_fraction)))))
        loss_fraction = float(np.clip(1.0 - target_mune / float(n_healthy), 0.01, 0.996))
    else:
        max_for_loss = min(max(240, int(round(1.50 * base.pool_cfg.n_units))), int(220 * target_mune))
        raw_healthy = int(round(base.pool_cfg.n_units * float(rng.uniform(0.70, 1.35))))
        n_healthy = max(target_mune + 1, min(max_for_loss, max(raw_healthy, target_mune + 5)))
        loss_fraction = float(np.clip(1.0 - target_mune / float(n_healthy), 0.01, 0.996))

    pool_cfg = replace(base.pool_cfg, n_units=n_healthy, seed=subj_seed)
    nerve_cfg = replace(
        base.nerve_cfg,
        muscle_radius_mm=base.nerve_cfg.muscle_radius_mm * float(rng.uniform(*variety.muscle_radius_range)),
        seed=subj_seed,
    )

    fiber_scale = float(np.clip(math.exp(float(rng.normal(0.0, variety.fibers_log_sd))), 0.50, 2.00))
    min_fib = max(20, int(round(base.muscle_cfg.min_fibers_per_mu * fiber_scale)))
    max_fib = max(min_fib + 20, int(round(base.muscle_cfg.max_fibers_per_mu * fiber_scale)))
    if base.key == "TA" and n_healthy > 180:
        max_fib = min(max_fib, 1600)
    muscle_cfg = replace(
        base.muscle_cfg,
        min_fibers_per_mu=min_fib,
        max_fibers_per_mu=max_fib,
        seed=subj_seed,
    )

    if clean:
        rec_cfg = replace(base.recording_cfg, enabled=False, include_stim_artifact=False, scan_drift_amp=0.0, seed=subj_seed)
    else:
        def _scale_noise(val: float, lo: float, hi: float) -> float:
            return float(np.clip(val * math.exp(float(rng.normal(0.0, 0.65))), lo, hi))

        bg_prob = (
            float(rng.uniform(0.0, 0.04))
            if float(rng.random()) < 0.35
            else float(rng.uniform(0.05, 0.50))
        )
        bg_prob *= BG_EMG_SCALE.get(base.key, (1.0, 1.0))[loss_fraction > 0.0]
        scan_drift = float(rng.uniform(0.005, 0.035)) if float(rng.random()) < 0.55 else 0.0
        evoked_scale = math.exp(float(rng.normal(0.0, 1.0)))
        evoked_uV = base.recording_cfg.evoked_noise_uV * EVOKED_NOISE_SCALE.get(base.key, (1.0, 1.0))[loss_fraction > 0.0]
        rec_cfg = replace(
            base.recording_cfg,
            enabled=True,
            include_stim_artifact=not no_artifact,
            drift_rms_uV=_scale_noise(base.recording_cfg.drift_rms_uV, 0.5, 110.0),
            hum60_rms_uV=_scale_noise(base.recording_cfg.hum60_rms_uV, 0.1, 22.0),
            white_rms_uV=_scale_noise(base.recording_cfg.white_rms_uV, 0.2, 28.0),
            artifact_peak_mV_per_mA=_scale_noise(base.recording_cfg.artifact_peak_mV_per_mA, 0.15, 3.0),
            artifact_tail_mV_per_mA=_scale_noise(base.recording_cfg.artifact_tail_mV_per_mA, 0.0005, 0.025),
            bg_emg_prob=bg_prob,
            twitch_jitter_rel=float(np.clip(base.recording_cfg.twitch_jitter_rel * evoked_scale**0.55, 0.0006, 0.014))
            if base.recording_cfg.twitch_jitter_rel > 0.0
            else 0.0,
            evoked_noise_uV=float(np.clip(evoked_uV * evoked_scale**0.65, 0.0, 200.0)),
            scan_drift_amp=scan_drift,
            seed=subj_seed,
        )

    sigma_r_S_m = float(np.clip(0.1 * math.exp(float(rng.normal(0.0, variety.sigma_r_log_sd))), 0.030, 0.32))
    g1_jitter = min(4.0, 0.05 * nerve_cfg.muscle_length_mm) * float(rng.uniform(-1.0, 1.0))
    g2_jitter = 7.0 * float(rng.uniform(-1.0, 1.0))
    thresh_mult = float(np.clip(math.exp(float(rng.normal(0.0, 0.36))), 0.45, 2.30))
    g2_x_sampled = max(base.g1_x_mm + 16.0, base.g2_x_mm + g2_jitter)
    custom_preset = replace(
        base,
        pool_cfg=pool_cfg,
        nerve_cfg=nerve_cfg,
        muscle_cfg=muscle_cfg,
        recording_cfg=rec_cfg,
        fat_thickness_mm=base.fat_thickness_mm * float(rng.uniform(*variety.fat_range)),
        g1_x_mm=float(np.clip(base.g1_x_mm + g1_jitter, 5.0, g2_x_sampled - 12.0)),
        g2_x_mm=float(g2_x_sampled),
        base_threshold_mA=base.base_threshold_mA * thresh_mult,
        sigma_r_S_m=sigma_r_S_m,
    )

    als_cfg = None
    if loss_fraction > 0.0:
        als_cfg = ALSConfig(
            loss_fraction=loss_fraction,
            ff_vulnerability=float(rng.uniform(1.0, 2.8)),
            max_expansion_factor=float(rng.uniform(2.5, 5.5) if clinic_group else rng.uniform(3.5, 7.5)),
            sprouting_heterogeneity_cv=float(rng.uniform(0.55, 1.00)),
            seed=subj_seed,
        )

    subj_dist_exp = base.dist_exponent * float(rng.uniform(0.60, 1.50))
    subj_nodal_cv = float(rng.uniform(0.05, 0.15))
    subj_rel_spread = float(rng.uniform(0.011, 0.024))
    scan_cfg1 = _sample_protocol_cfg(
        base,
        rng,
        n_ramp_stimuli=n_ramp_stimuli,
        vary_protocol=vary_protocol,
        seed=subj_seed,
        dist_exponent=subj_dist_exp,
        rel_spread_mean=subj_rel_spread,
        nodal_scatter_cv=subj_nodal_cv,
        real_protocol=real_protocol,
        unit_loss=loss_fraction > 0.0,
    )
    scan_cfg2 = _sample_protocol_cfg(
        base,
        rng,
        n_ramp_stimuli=n_ramp_stimuli,
        vary_protocol=vary_protocol,
        seed=int(rng.integers(1, 2**31 - 1)),
        dist_exponent=subj_dist_exp,
        rel_spread_mean=subj_rel_spread,
        nodal_scatter_cv=subj_nodal_cv,
        real_protocol=real_protocol,
        unit_loss=loss_fraction > 0.0,
    )
    if base.key in THRESHOLD_VARIETY:
        tv = THRESHOLD_VARIETY[base.key][loss_fraction > 0.0]
        current = tv.current_scale * float(np.clip(math.exp(float(rng.normal(0.0, tv.current_log_sd))), 0.40, 2.50))
        radius = tv.nerve_radius_scale * math.exp(float(rng.normal(0.0, tv.nerve_radius_log_sd)))
        nodal_cv = tv.nodal_scatter_cv * math.exp(float(rng.normal(0.0, tv.nodal_scatter_log_sd)))
        custom_preset = replace(
            custom_preset,
            base_threshold_mA=base.base_threshold_mA * current,
            nerve_cfg=replace(
                nerve_cfg,
                trunk_radius_mm=base.nerve_cfg.trunk_radius_mm * radius,
                n_fascicles=int(rng.integers(1, tv.max_fascicles + 1)),
                fascicle_rotation_rad=float(rng.uniform(0.0, 2.0 * math.pi)),
            ),
        )
        nodal = dict(
            nodal_scatter_cv=nodal_cv,
            nodal_tail=tv.nodal_tail,
            nodal_clip=tv.nodal_clip,
            rel_spread_mean=subj_rel_spread * tv.rel_spread_scale,
        )
        scan_cfg1, scan_cfg2 = replace(scan_cfg1, **nodal), replace(scan_cfg2, **nodal)
    return custom_preset, als_cfg, scan_cfg1, scan_cfg2


def generate_batch(
    n_scans: int,
    muscles: list[str],
    retest: bool = True,
    n_ramp_stimuli: int = 500,
    mune_min: int = 1,
    mune_max: int | None = None,
    vary_protocol: bool = False,
    real_protocol: bool = False,
    clinic: bool = False,
    als_fraction: float = 0.5,
    retest_settings: dict[str, float] | None = None,
    fs_hz: int = 10_000,
    save_waveforms: bool = False,
    waveform_dtype: str = "float16",
    compress: bool = False,
    clean: bool = False,
    no_artifact: bool = False,
    seed: int = 2026,
    out_path: Path = Path("runs/batch_v1.npz"),
) -> dict[str, object]:
    """Generate a GPU batch of CMAP scans (and Visit-1/2 pairs) saved as .npz + .json."""
    if n_scans <= 0:
        raise ValueError("n_scans must be >= 1")
    muscle_keys = [get_preset(m).key for m in muscles]
    real_protocol = real_protocol or clinic
    if vary_protocol and real_protocol:
        raise ValueError("Choose either the varied or the real protocol, not both")
    if clinic and any(k != "APB" for k in muscle_keys):
        raise ValueError("The realistic clinic is only fitted for APB")

    device = get_device(prefer_cuda=True)
    if device.type == "cuda":
        torch.backends.cuda.cufft_plan_cache.max_size = 32
    dev_info = device_summary(device)
    rng = np.random.default_rng(seed)

    probe_cfg = CMAPScanConfig(n_ramp_stimuli=n_ramp_stimuli, seed=seed)
    n_stim_fixed = probe_cfg.n_floor_flanks + probe_cfg.n_ramp_stimuli + probe_cfg.n_ceil_flanks
    s_max = (760 + 60 + 60) if vary_protocol else (1400 + 23) if real_protocol else n_stim_fixed

    # Pre-flight: the result arrays below are filled in place, so their size is known up front.
    n_big = 5 * (2 if retest else 1)
    est_mb = (n_big * n_scans * s_max * 4) / 2**20
    avail_mb = host_available_mb()
    print(f"Memory check: result arrays need ~{est_mb:.0f} MB RAM (checking for 2x that, as a safety margin); "
          f"{avail_mb:.0f} MB available", flush=True)
    if avail_mb == avail_mb and 2.0 * est_mb > 0.9 * avail_mb:
        raise MemoryError(
            f"Not enough free RAM: need ~{2 * est_mb:.0f} MB, {avail_mb:.0f} MB available. Use fewer --n-scans per run."
        )
    mem_base: tuple[float, float] | None = None
    n_oom_retries = 0

    v1_stim_mA = np.zeros((n_scans, s_max), dtype=np.float32)
    v1_resp_mV = np.zeros((n_scans, s_max), dtype=np.float32)
    v1_p2p_mV = np.zeros((n_scans, s_max), dtype=np.float32)
    v1_area_mV_ms = np.zeros((n_scans, s_max), dtype=np.float32)
    v1_scalar_mV = np.zeros((n_scans, s_max), dtype=np.float32)
    v1_len = np.empty(n_scans, dtype=np.int32)
    v1_supramax_mV = np.empty(n_scans, dtype=np.float32)
    v1_s50_mA = np.empty(n_scans, dtype=np.float32)
    v1_cancel_pct = np.empty(n_scans, dtype=np.float32)
    v1_rel_width = np.empty(n_scans, dtype=np.float32)
    v1_top_foot_ratio = np.empty(n_scans, dtype=np.float32)
    v1_foot_sd_mV = np.empty(n_scans, dtype=np.float32)
    v1_n_eff = np.empty(n_scans, dtype=np.float32)
    v1_n_95 = np.empty(n_scans, dtype=np.int32)
    v1_n_90 = np.empty(n_scans, dtype=np.int32)
    v1_n_above_15uV = np.empty(n_scans, dtype=np.int32)

    true_mune = np.empty(n_scans, dtype=np.int32)
    n_healthy_orig = np.empty(n_scans, dtype=np.int32)
    loss_fraction_arr = np.empty(n_scans, dtype=np.float32)
    muscle_id = np.empty(n_scans, dtype=np.int32)
    n_fibers = np.empty(n_scans, dtype=np.int32)
    reinnervation_pct = np.empty(n_scans, dtype=np.float32)
    mean_expansion = np.empty(n_scans, dtype=np.float32)

    if retest:
        v2_stim_mA = np.zeros((n_scans, s_max), dtype=np.float32)
        v2_resp_mV = np.zeros((n_scans, s_max), dtype=np.float32)
        v2_p2p_mV = np.zeros((n_scans, s_max), dtype=np.float32)
        v2_area_mV_ms = np.zeros((n_scans, s_max), dtype=np.float32)
        v2_scalar_mV = np.zeros((n_scans, s_max), dtype=np.float32)
        v2_len = np.empty(n_scans, dtype=np.int32)
        v2_supramax_mV = np.empty(n_scans, dtype=np.float32)
        v2_s50_mA = np.empty(n_scans, dtype=np.float32)
        v2_cancel_pct = np.empty(n_scans, dtype=np.float32)
        v2_n_eff = np.empty(n_scans, dtype=np.float32)
        v2_n_95 = np.empty(n_scans, dtype=np.int32)
        v2_n_90 = np.empty(n_scans, dtype=np.int32)
        v2_n_above_15uV = np.empty(n_scans, dtype=np.int32)
        dlog_peak = np.empty(n_scans, dtype=np.float32)
        dlog_s50 = np.empty(n_scans, dtype=np.float32)
        smup_corr = np.empty(n_scans, dtype=np.float32)
        thresh_corr = np.empty(n_scans, dtype=np.float32)

    np_wave_dtype = np.float16 if waveform_dtype == "float16" else np.float32
    v1_wave_list: list[np.ndarray] = []
    v2_wave_list: list[np.ndarray] = []
    v1_wave_len = np.empty(n_scans, dtype=np.int32)
    v2_wave_len = np.empty(n_scans, dtype=np.int32)
    wave_t0_ms: float | None = None

    proto_desc = "variable (246..880, indep V1/V2)" if vary_protocol else str(n_stim_fixed)
    if real_protocol:
        proto_desc = "real protocol (0.2 % steps)"
    print(
        f"Starting GPU batch generation: {n_scans} subjects x {'2 visits' if retest else '1 visit'} | "
        f"Muscles: {muscle_keys} | MUNE: {mune_min}..{mune_max} | Stimuli/scan: {proto_desc} | "
        f"Device: {dev_info.get('gpu_name', dev_info['device'])}",
        flush=True,
    )
    t_start = time.perf_counter()
    log_every = max(1, min(25, n_scans // 4))

    for i in range(n_scans):
        m_key = muscle_keys[i % len(muscle_keys)]
        preset, als_cfg, scan_cfg1, scan_cfg2 = sample_subject_config(
            m_key,
            rng=rng,
            n_ramp_stimuli=n_ramp_stimuli,
            mune_min=mune_min,
            mune_max=mune_max,
            vary_protocol=vary_protocol,
            clean=clean,
            no_artifact=no_artifact,
            clinic_group=("ALS" if float(rng.random()) < als_fraction else "HC") if clinic else None,
            real_protocol=real_protocol,
        )

        for attempt in range(2):
            try:
                pool = build_pool(preset.pool_cfg, device=device)
                nerve = build_nerve(pool, config=preset.nerve_cfg)
                muscle = build_muscle(pool, nerve, nerve_cfg=preset.nerve_cfg, config=preset.muscle_cfg)

                n_healthy_orig[i] = int(pool.n_units)
                muscle_id[i] = MUSCLE_ID_MAP[m_key]

                fiber_delay_ms = None
                fiber_radius_mm = None
                expansion_ratio = None
                if als_cfg is not None:
                    rem = apply_als_remodeling(pool, nerve, muscle, nerve_cfg=preset.nerve_cfg, config=als_cfg)
                    pool = rem.pool
                    nerve = rem.nerve
                    muscle = rem.muscle
                    fiber_delay_ms = rem.fiber_delay_ms
                    fiber_radius_mm = rem.fiber_radius_mm
                    expansion_ratio = rem.expansion_ratio
                    loss_fraction_arr[i] = float(als_cfg.loss_fraction)
                    reinnervation_pct[i] = float(rem.stats["reinnervation_pct"])
                    mean_expansion[i] = float(rem.stats["mean_expansion"])
                else:
                    loss_fraction_arr[i] = 0.0
                    reinnervation_pct[i] = 0.0
                    mean_expansion[i] = 1.0

                true_mune[i] = int(pool.n_units)
                n_fibers[i] = int(muscle.n_fibers)

                if retest:
                    settings = {
                        "noise_log_sd": 0.45,
                        "seed": int(rng.integers(1, 2**31 - 1)),
                        **RETEST_OVERRIDES.get(m_key, {}),
                        **(retest_settings or {}),
                    }
                    retest_cfg = RetestPerturbationConfig(**settings)
                    pair = simulate_retest_pair(
                        pool,
                        nerve,
                        muscle,
                        preset,
                        fs_hz=fs_hz,
                        config=scan_cfg1,
                        recording_cfg=preset.recording_cfg,
                        fiber_delay_ms=fiber_delay_ms,
                        fiber_radius_mm=fiber_radius_mm,
                        expansion_ratio=expansion_ratio,
                        retest_cfg=retest_cfg,
                        rng=rng,
                        config2=scan_cfg2,
                    )
                    res1 = pair["visit1"]
                    res2 = pair["visit2"]
                    m1 = pair["metrics1"]
                    m2 = pair["metrics2"]
                    pm = pair["pair_metrics"]

                    n2 = int(res2["stimuli_mA"].numel())
                    v2_len[i] = n2
                    v2_stim_mA[i, :n2] = res2["stimuli_mA"].detach().cpu().numpy()
                    v2_resp_mV[i, :n2] = res2["cmap_neg_peak_mV"].detach().cpu().numpy()
                    v2_p2p_mV[i, :n2] = res2["cmap_p2p_mV"].detach().cpu().numpy()
                    v2_area_mV_ms[i, :n2] = res2["cmap_area_mV_ms"].detach().cpu().numpy()
                    v2_scalar_mV[i, :n2] = res2["scalar_sum_mV"].detach().cpu().numpy()
                    v2_supramax_mV[i] = float(m2["supramax_neg_peak_mV"])
                    v2_s50_mA[i] = float(m2["s50_mA"])
                    v2_cancel_pct[i] = float(m2["phase_cancel_pct"])
                    v2_n_eff[i], v2_n_95[i], v2_n_90[i], v2_n_above_15uV[i] = _smup_observable_counts(
                        res2["smup_neg_peaks_mV"]
                    )
                    dlog_peak[i] = float(pm["dlog_peak"])
                    dlog_s50[i] = float(pm["dlog_s50"])
                    smup_corr[i] = float(pm["smup_corr"])
                    thresh_corr[i] = float(pm["thresh_corr"])
                else:
                    res1 = simulate_cmap_scan(
                        pool,
                        nerve,
                        muscle,
                        preset,
                        fs_hz=fs_hz,
                        config=scan_cfg1,
                        recording_cfg=preset.recording_cfg,
                        fiber_delay_ms=fiber_delay_ms,
                        fiber_radius_mm=fiber_radius_mm,
                        expansion_ratio=expansion_ratio,
                    )
                    m1 = compute_scan_summary_metrics(
                        res1["stimuli_mA"],
                        res1["cmap_neg_peak_mV"],
                        res1["cmap_p2p_mV"],
                        res1["cmap_area_mV_ms"],
                        res1["scalar_sum_mV"],
                        n_ceil_flanks=scan_cfg1.n_ceil_flanks,
                    )
                    res2 = None
                break
            except torch.OutOfMemoryError:
                # One unusually large subject can exhaust GPU memory: free everything and retry it once.
                pool = nerve = muscle = pair = res1 = res2 = None
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if attempt == 1:
                    raise
                print(f"  [warn] GPU out of memory on subject {i + 1}; cleared cache and retrying once", flush=True)
                n_oom_retries += 1

        n1 = int(res1["stimuli_mA"].numel())
        v1_len[i] = n1
        v1_stim_mA[i, :n1] = res1["stimuli_mA"].detach().cpu().numpy()
        v1_resp_mV[i, :n1] = res1["cmap_neg_peak_mV"].detach().cpu().numpy()
        v1_p2p_mV[i, :n1] = res1["cmap_p2p_mV"].detach().cpu().numpy()
        v1_area_mV_ms[i, :n1] = res1["cmap_area_mV_ms"].detach().cpu().numpy()
        v1_scalar_mV[i, :n1] = res1["scalar_sum_mV"].detach().cpu().numpy()
        v1_supramax_mV[i] = float(m1["supramax_neg_peak_mV"])
        v1_s50_mA[i] = float(m1["s50_mA"])
        v1_cancel_pct[i] = float(m1["phase_cancel_pct"])
        v1_n_eff[i], v1_n_95[i], v1_n_90[i], v1_n_above_15uV[i] = _smup_observable_counts(
            res1["smup_neg_peaks_mV"]
        )

        rw, tf, f_sd = _scan_calib_diagnostics(
            res1["stimuli_mA"],
            res1["cmap_neg_peak_mV"],
            m1,
            n_floor=scan_cfg1.n_floor_flanks,
            n_ceil=scan_cfg1.n_ceil_flanks,
        )
        v1_rel_width[i] = rw
        v1_top_foot_ratio[i] = tf
        v1_foot_sd_mV[i] = f_sd

        if save_waveforms:
            if wave_t0_ms is None:
                wave_t0_ms = float(res1["cmap_time_ms"][0].item())
            w1 = res1["cmap_waveforms_mV"].detach().cpu().numpy().astype(np_wave_dtype, copy=False)
            v1_wave_len[i] = w1.shape[1]
            v1_wave_list.append(w1)
            if res2 is not None:
                w2 = res2["cmap_waveforms_mV"].detach().cpu().numpy().astype(np_wave_dtype, copy=False)
                v2_wave_len[i] = w2.shape[1]
                v2_wave_list.append(w2)

        # Release this subject's GPU tensors before the next one is built (otherwise two subjects coexist at peak).
        pool = nerve = muscle = pair = res1 = res2 = rem = None
        fiber_delay_ms = fiber_radius_mm = expansion_ratio = None

        if (i + 1) % log_every == 0 or (i + 1) == n_scans:
            elapsed = max(1e-6, time.perf_counter() - t_start)
            rate = (i + 1) / elapsed
            visits_rate = rate * (2.0 if retest else 1.0)
            eta = (n_scans - (i + 1)) / max(1e-6, rate)
            g_alloc, g_res, g_total = gpu_mem_mb(device)
            rss = host_rss_mb()
            print(
                f"  [{i + 1:4d}/{n_scans}] {elapsed:5.1f}s elapsed | "
                f"{rate:.2f} scans/s ({visits_rate:.2f} visits/s) | ETA {eta:.1f}s | "
                f"RAM {rss:.0f} MB | GPU {g_alloc:.0f}/{g_res:.0f} MB used/held",
                flush=True,
            )
            # Leak guard. Between subjects nothing should stay on the GPU and RAM should stay flat
            # (except the result arrays filling in, at most est_mb, and the saved waveform list).
            if mem_base is None:
                mem_base = (g_alloc, rss)
            else:
                g_peak = torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else 0.0
                if device.type == "cuda" and g_alloc - mem_base[0] > 256.0:
                    gc.collect()
                    torch.cuda.empty_cache()
                    g_alloc2, _, _ = gpu_mem_mb(device)
                    print(
                        f"  [warn] GPU memory left over between subjects grew by {g_alloc - mem_base[0]:.0f} MB; "
                        f"after cleanup {g_alloc2 - mem_base[0]:.0f} MB above start",
                        flush=True,
                    )
                    if g_alloc2 > 0.85 * g_total:
                        raise MemoryError(
                            f"GPU memory still {g_alloc2:.0f} of {g_total:.0f} MB after cleanup: likely a leak, stopping"
                        )
                elif device.type == "cuda" and g_peak > 0.90 * g_total:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                if not save_waveforms and rss - mem_base[1] > 2048.0 + est_mb:
                    gc.collect()
                    rss2 = host_rss_mb()
                    print(f"  [warn] RAM grew {rss2 - mem_base[1]:.0f} MB since start of loop", flush=True)
                    avail = host_available_mb()
                    if avail == avail and avail < 1024.0:
                        raise MemoryError(f"only {avail:.0f} MB RAM left and this run keeps growing: stopping")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t_start
    scans_per_sec = n_scans / max(1e-6, wall_s)
    visits_per_sec = scans_per_sec * (2.0 if retest else 1.0)

    # Trim scan dimension tightly when vary_protocol=True produced shorter max length than s_max.
    actual_s_max = int(max(v1_len.max(), v2_len.max() if retest else 0))

    payload: dict[str, np.ndarray] = {
        "v1_stim_mA": v1_stim_mA[:, :actual_s_max],
        "v1_resp_mV": v1_resp_mV[:, :actual_s_max],
        "v1_p2p_mV": v1_p2p_mV[:, :actual_s_max],
        "v1_area_mV_ms": v1_area_mV_ms[:, :actual_s_max],
        "v1_scalar_mV": v1_scalar_mV[:, :actual_s_max],
        "v1_len": v1_len,
        "v1_supramax_mV": v1_supramax_mV,
        "v1_s50_mA": v1_s50_mA,
        "v1_cancel_pct": v1_cancel_pct,
        "v1_rel_width": v1_rel_width,
        "v1_top_foot_ratio": v1_top_foot_ratio,
        "v1_foot_sd_mV": v1_foot_sd_mV,
        "v1_n_eff": v1_n_eff,
        "v1_n_95": v1_n_95,
        "v1_n_90": v1_n_90,
        "v1_n_above_15uV": v1_n_above_15uV,
        "true_mune": true_mune,
        "n_healthy_orig": n_healthy_orig,
        "loss_fraction": loss_fraction_arr,
        "muscle_id": muscle_id,
        "n_fibers": n_fibers,
        "reinnervation_pct": reinnervation_pct,
        "mean_expansion": mean_expansion,
        "clinic": np.asarray(clinic),
    }
    if retest:
        payload.update(
            {
                "v2_stim_mA": v2_stim_mA[:, :actual_s_max],
                "v2_resp_mV": v2_resp_mV[:, :actual_s_max],
                "v2_p2p_mV": v2_p2p_mV[:, :actual_s_max],
                "v2_area_mV_ms": v2_area_mV_ms[:, :actual_s_max],
                "v2_scalar_mV": v2_scalar_mV[:, :actual_s_max],
                "v2_len": v2_len,
                "v2_supramax_mV": v2_supramax_mV,
                "v2_s50_mA": v2_s50_mA,
                "v2_cancel_pct": v2_cancel_pct,
                "v2_n_eff": v2_n_eff,
                "v2_n_95": v2_n_95,
                "v2_n_90": v2_n_90,
                "v2_n_above_15uV": v2_n_above_15uV,
                "dlog_peak": dlog_peak,
                "dlog_s50": dlog_s50,
                "smup_corr": smup_corr,
                "thresh_corr": thresh_corr,
            }
        )

    if save_waveforms:
        l_max = int(max(v1_wave_len.max(), v2_wave_len.max() if retest else 0))
        dt_ms = 1000.0 / float(fs_hz)
        t0_ms = wave_t0_ms if wave_t0_ms is not None else -5.0
        payload["waveform_time_ms"] = (t0_ms + np.arange(l_max, dtype=np.float32) * dt_ms).astype(np.float32)
        payload["v1_waveform_len"] = v1_wave_len

        v1_waves = np.zeros((n_scans, actual_s_max, l_max), dtype=np_wave_dtype)
        for idx, w in enumerate(v1_wave_list):
            v1_waves[idx, : v1_len[idx], : w.shape[1]] = w
        payload["v1_waveforms_mV"] = v1_waves

        if retest:
            payload["v2_waveform_len"] = v2_wave_len
            v2_waves = np.zeros((n_scans, actual_s_max, l_max), dtype=np_wave_dtype)
            for idx, w in enumerate(v2_wave_list):
                v2_waves[idx, : v2_len[idx], : w.shape[1]] = w
            payload["v2_waveforms_mV"] = v2_waves

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if compress:
        np.savez_compressed(out_path, **payload)
    else:
        np.savez(out_path, **payload)

    rel_w_med = float(np.median(v1_rel_width))
    tf_ratio_med = float(np.median(v1_top_foot_ratio))

    def _safe_corr_np(x: np.ndarray, y: np.ndarray) -> float:
        if x.size <= 2:
            return 0.0
        sx, sy = float(np.std(x)), float(np.std(y))
        if sx <= 1e-12 or sy <= 1e-12:
            return 0.0
        return float(np.corrcoef(x, y)[0, 1])

    log_mune = np.log(np.maximum(true_mune.astype(np.float64), 1.0))
    log_peak = np.log(np.maximum(v1_supramax_mV.astype(np.float64), 1e-4))
    log_foot_snr = np.log(np.maximum(v1_foot_sd_mV.astype(np.float64), 1e-6) / np.maximum(v1_supramax_mV.astype(np.float64), 1e-4))
    corr_peak = _safe_corr_np(log_mune, log_peak)
    corr_foot_snr = _safe_corr_np(log_mune, log_foot_snr)
    hc_mask = true_mune >= 80
    hc_corr_foot_snr = _safe_corr_np(log_mune[hc_mask], log_foot_snr[hc_mask]) if int(hc_mask.sum()) >= 5 else 0.0

    meta: dict[str, object] = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": dev_info,
        "n_scans": n_scans,
        "retest": retest,
        "muscles": muscle_keys,
        "muscle_id_map": MUSCLE_ID_MAP,
        "n_stimuli": None if vary_protocol or real_protocol else actual_s_max,
        "vary_protocol": vary_protocol,
        "real_protocol": real_protocol,
        "clinic": clinic,
        "retest_settings": retest_settings or {},
        "max_stimuli": actual_s_max,
        "fs_hz": fs_hz,
        "save_waveforms": save_waveforms,
        "waveform_dtype": waveform_dtype if save_waveforms else None,
        "wall_time_s": round(wall_s, 3),
        "gpu_oom_retries": n_oom_retries,
        "peak_gpu_reserved_mb": round(torch.cuda.max_memory_reserved(device) / 2**20, 1) if device.type == "cuda" else 0.0,
        "scans_per_sec": round(scans_per_sec, 3),
        "visits_per_sec": round(visits_per_sec, 3),
        "mune_stats": {
            "min": int(true_mune.min()),
            "p10": round(float(np.percentile(true_mune, 10)), 1),
            "median": round(float(np.median(true_mune)), 1),
            "p90": round(float(np.percentile(true_mune, 90)), 1),
            "max": int(true_mune.max()),
        },
        "neff_stats": {
            "min": round(float(v1_n_eff.min()), 2),
            "p10": round(float(np.percentile(v1_n_eff, 10)), 2),
            "median": round(float(np.median(v1_n_eff)), 2),
            "p90": round(float(np.percentile(v1_n_eff, 90)), 2),
            "max": round(float(v1_n_eff.max()), 2),
        },
        "phase_cancel_median_pct": round(float(np.median(v1_cancel_pct)), 2),
        "supramax_mV_median": round(float(np.median(v1_supramax_mV)), 3),
        "rel_width_median": round(rel_w_med, 3),
        "top_foot_sd_ratio_median": round(tf_ratio_med, 2),
        "corr_log_mune_log_peak": round(corr_peak, 4),
        "corr_log_mune_log_foot_snr": round(corr_foot_snr, 4),
        "hc_corr_log_mune_log_foot_snr": round(hc_corr_foot_snr, 4),
    }
    if retest:
        ddof = 1 if n_scans > 1 else 0
        meta["retest_peak_sem_pct"] = round(float(np.std(dlog_peak, ddof=ddof) / math.sqrt(2.0) * 100.0), 2)
        meta["retest_s50_sem_pct"] = round(float(np.std(dlog_s50, ddof=ddof) / math.sqrt(2.0) * 100.0), 2)
        dlog_neff = np.log(np.maximum(v2_n_eff.astype(np.float64), 1.0) / np.maximum(v1_n_eff.astype(np.float64), 1.0))
        dlog_n95 = np.log(np.maximum(v2_n_95.astype(np.float64), 1.0) / np.maximum(v1_n_95.astype(np.float64), 1.0))
        meta["retest_neff_sem_pct"] = round(float(np.std(dlog_neff, ddof=ddof) / math.sqrt(2.0) * 100.0), 2)
        meta["retest_n95_sem_pct"] = round(float(np.std(dlog_n95, ddof=ddof) / math.sqrt(2.0) * 100.0), 2)
        meta["mean_smup_corr"] = round(float(np.mean(smup_corr)), 4)
        meta["mean_thresh_corr"] = round(float(np.mean(thresh_corr)), 4)

    meta_path = out_path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"\nSaved batch dataset ({size_mb:.2f} MB) -> {out_path.resolve()}")
    print(f"Saved metadata JSON -> {meta_path.resolve()}")
    print(
        f"Throughput: {scans_per_sec:.2f} scans/s ({visits_per_sec:.2f} visits/s) in {wall_s:.2f} s | "
        f"True MUNE: {meta['mune_stats']['min']}..{meta['mune_stats']['max']} (median {meta['mune_stats']['median']})"
    )
    print(
        f"Calibration: rel_width med={rel_w_med:.3f} | top/foot SD med={tf_ratio_med:.2f}x | "
        f"Phase Cancel med={meta['phase_cancel_median_pct']:.1f}% | Supramax med={meta['supramax_mV_median']:.2f} mV"
    )
    print(
        f"Decorrelation: corr(logMUNE, logPeak)={corr_peak:+.3f} | "
        f"corr(logMUNE, logFootSNR)={corr_foot_snr:+.3f} (HC {hc_corr_foot_snr:+.3f})"
    )
    if retest:
        print(
            f"Retest SEM: Peak={meta['retest_peak_sem_pct']:.2f}% | S50={meta['retest_s50_sem_pct']:.2f}% | "
            f"Mean SMUP r={meta['mean_smup_corr']:.4f} | Mean Thresh r={meta['mean_thresh_corr']:.4f}"
        )
    return meta


def _parse_retest_settings(pairs: list[str]) -> dict[str, float | bool]:
    """Turn NAME=VALUE words into retest settings, refusing names that do not exist."""
    known = RetestPerturbationConfig.__dataclass_fields__
    settings: dict[str, float | bool] = {}
    for pair in pairs:
        name, _, value = pair.partition("=")
        if name not in known or not value:
            raise SystemExit(f"Unknown retest setting '{pair}'. Known: {', '.join(k for k in known if k != 'seed')}")
        settings[name] = value.lower() == "true" if value.lower() in ("true", "false") else float(value)
    return settings


def main() -> None:
    """CLI entry point for GPU batch dataset export."""
    parser = argparse.ArgumentParser(description="Batch-export GPU CMAP scans (and Visit-1/2 retest pairs).")
    parser.add_argument("--n-scans", type=int, default=20, help="Number of subjects / scans to generate")
    parser.add_argument("--muscles", nargs="+", default=["APB", "ADM", "TA"], help="Muscle presets to cycle")
    parser.add_argument(
        "--retest",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Simulate Visit-1 and physical Visit-2 retest pairs",
    )
    parser.add_argument("--n-stim", type=int, default=500, help="Ramp stimuli per scan (when not varying)")
    parser.add_argument("--mune-min", type=int, default=1, help="Minimum true MUNE in cohort")
    parser.add_argument(
        "--mune-max",
        type=int,
        default=None,
        help="Maximum true MUNE in cohort (default: 250 for APB/ADM, 400 for TA)",
    )
    parser.add_argument(
        "--vary-protocol",
        action="store_true",
        help="Sample variable ramp/flank counts (240..760 ramp, 5..55 flanks) padded to max length",
    )
    parser.add_argument(
        "--real-protocol", action="store_true", help="Pulse like the real scans: 0.2 %% steps, constant pulses at the top only"
    )
    parser.add_argument(
        "--clinic", action="store_true", help="Realistic healthy and ALS people (APB only); implies --real-protocol"
    )
    parser.add_argument("--als-fraction", type=float, default=0.5, help="Share of ALS people with --clinic")
    parser.add_argument(
        "--retest-set",
        nargs="+",
        default=[],
        metavar="NAME=VALUE",
        help="Change what differs between visits, e.g. g1_dx_mm=0 gray_zone_log_sd=0.2 (names from RetestPerturbationConfig)",
    )
    parser.add_argument("--fs", type=int, default=10_000, help="Recording sampling rate (Hz)")
    parser.add_argument("--save-waveforms", action="store_true", help="Include padded 10 kHz waveforms in .npz")
    parser.add_argument(
        "--waveform-dtype",
        choices=["float16", "float32"],
        default="float16",
        help="Storage dtype for exported 10 kHz waveforms",
    )
    parser.add_argument("--compress", action="store_true", help="Use compressed .npz output")
    parser.add_argument("--clean", action="store_true", help="Disable realistic recording noise/artifacts")
    parser.add_argument("--no-artifact", action="store_true", help="Keep noise/AC filter without stimulus artifact")
    parser.add_argument("--seed", type=int, default=2026, help="Batch random seed")
    parser.add_argument("--out", type=Path, default=Path("runs/batch_v1.npz"), help="Output .npz path")
    args = parser.parse_args()

    generate_batch(
        n_scans=args.n_scans,
        muscles=args.muscles,
        retest=args.retest,
        n_ramp_stimuli=args.n_stim,
        mune_min=args.mune_min,
        mune_max=args.mune_max,
        vary_protocol=args.vary_protocol,
        real_protocol=args.real_protocol,
        clinic=args.clinic,
        als_fraction=args.als_fraction,
        retest_settings=_parse_retest_settings(args.retest_set),
        fs_hz=args.fs,
        save_waveforms=args.save_waveforms,
        waveform_dtype=args.waveform_dtype,
        compress=args.compress,
        clean=args.clean,
        no_artifact=args.no_artifact,
        seed=args.seed,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
