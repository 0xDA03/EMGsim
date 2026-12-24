"""Realistic Qtrac-calibrated recording, artifact, noise, and AC-coupling layer."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import warp as wp


def _warp_device_for(device: torch.device) -> str:
    """Map a PyTorch device to a Warp device string."""
    if device.type == "cuda":
        idx = 0 if device.index is None else device.index
        return f"cuda:{idx}"
    return "cpu"


@wp.kernel
def _gaussian_smooth_kernel(
    x: wp.array2d(dtype=float),
    kern: wp.array(dtype=float),
    half: int,
    n_samples: int,
    y: wp.array2d(dtype=float),
):
    """Apply replicate-padded 1D convolution across rows without cuDNN plan caching."""
    s, t = wp.tid()
    acc = float(0.0)
    for d in range(-half, half + 1):
        idx = wp.min(wp.max(t + d, 0), n_samples - 1)
        acc = acc + x[s, idx] * kern[d + half]
    y[s, t] = acc


@wp.kernel
def _ac_highpass_kernel(
    x: wp.array2d(dtype=float),
    alpha: float,
    n_samples: int,
    y: wp.array2d(dtype=float),
):
    """Causal 1st-order RC high-pass IIR recurrence without cuDNN plan caching."""
    s = wp.tid()
    if n_samples <= 0:
        return
    x_prev = x[s, 0]
    y_prev = alpha * x_prev
    y[s, 0] = y_prev
    for t in range(1, n_samples):
        x_cur = x[s, t]
        y_cur = alpha * (y_prev + x_cur - x_prev)
        y[s, t] = y_cur
        x_prev = x_cur
        y_prev = y_cur


@dataclass(frozen=True)
class RecordingConfig:
    """Parameters for realistic surface EMG/CMAP recording physics and artifacts."""

    enabled: bool = True
    pre_stim_ms: float = 5.0

    # Finite electrode averaging & AC-coupled amplifier response
    elec_smooth_sigma_ms: float = 0.65
    hp_cutoff_hz: float = 5.0

    # Stimulus artifact & polarization recovery tail (t >= 0 ms)
    include_stim_artifact: bool = True
    artifact_peak_mV_per_mA: float = 0.85
    artifact_clip_mV: float = 20.0
    artifact_tail_mV_per_mA: float = 0.012
    artifact_tail_tau_ms: float = 35.0

    # Baseline noise & hum (calibrated to QTGdata pre-stimulus spectra)
    drift_rms_uV: float = 15.0
    hum60_rms_uV: float = 4.0
    hf_tone_hz: float = 1775.0
    hf_tone_rms_uV: float = 1.5
    white_rms_uV: float = 3.5

    # Incomplete relaxation / spontaneous resting MUAPs
    bg_emg_prob: float = 0.20
    bg_emg_max_spikes: int = 3

    # Beat-to-beat noise carried by the response itself. Two forms; either can be 0.
    # Proportional to the CMAP (ADM and TA, not checked against recordings):
    twitch_jitter_rel: float = 0.0045
    # Fixed SD as soon as anything responds (APB). Real scans are about six times noisier at full response than
    # with nothing firing, but the noise is already that loud at 5-25 % of full height, and people with taller
    # CMAPs do not have more of it.
    evoked_noise_uV: float = 0.0
    evoked_noise_corr: float = 0.58  # correlation between one pulse and the next (slow wander)
    scan_drift_amp: float = 0.0
    descending_scan_drift: bool = True

    # Qtrac ADC step (MICROVOLTS_PER_COUNT = 2.036 uV); 0 disables quantization
    quantize_uV: float = 2.036
    seed: int = 42


def apply_electrode_smoothing(
    waveforms_mV: torch.Tensor,
    fs_hz: int,
    sigma_ms: float,
) -> torch.Tensor:
    """Spatially smooth evoked waveforms over finite electrode disc width."""
    if sigma_ms <= 0.0 or waveforms_mV.numel() == 0:
        return waveforms_mV
    was_1d = waveforms_mV.ndim == 1
    x2d = (waveforms_mV.unsqueeze(0) if was_1d else waveforms_mV).contiguous()
    n_stim, n_samp = x2d.shape

    sigma_samp = sigma_ms * float(fs_hz) / 1000.0
    half = max(1, int(math.ceil(3.5 * sigma_samp)))
    k = torch.arange(-half, half + 1, device=x2d.device, dtype=torch.float32)
    kern = torch.exp(-0.5 * (k / max(1e-6, sigma_samp)) ** 2)
    kern = (kern / kern.sum()).contiguous()

    y2d = torch.empty_like(x2d)
    wp.init()
    wp_dev = _warp_device_for(x2d.device)
    wp.launch(
        kernel=_gaussian_smooth_kernel,
        dim=(n_stim, n_samp),
        inputs=[wp.from_torch(x2d), wp.from_torch(kern), int(half), int(n_samp)],
        outputs=[wp.from_torch(y2d)],
        device=wp_dev,
    )
    wp.synchronize_device(wp_dev)
    return y2d.squeeze(0) if was_1d else y2d


def apply_ac_highpass(
    waveforms_mV: torch.Tensor,
    fs_hz: int,
    cutoff_hz: float,
) -> torch.Tensor:
    """Apply a causal 1st-order RC high-pass filter matching AC amplifier coupling."""
    if cutoff_hz <= 0.0 or waveforms_mV.numel() == 0:
        return waveforms_mV
    was_1d = waveforms_mV.ndim == 1
    x2d = (waveforms_mV.unsqueeze(0) if was_1d else waveforms_mV).contiguous()
    n_stim, n_samples = x2d.shape
    dt = 1.0 / float(fs_hz)
    rc = 1.0 / (2.0 * math.pi * float(cutoff_hz))
    alpha = rc / (rc + dt)

    y2d = torch.empty_like(x2d)
    wp.init()
    wp_dev = _warp_device_for(x2d.device)
    wp.launch(
        kernel=_ac_highpass_kernel,
        dim=n_stim,
        inputs=[wp.from_torch(x2d), float(alpha), int(n_samples)],
        outputs=[wp.from_torch(y2d)],
        device=wp_dev,
    )
    wp.synchronize_device(wp_dev)
    return y2d.squeeze(0) if was_1d else y2d


def synthesize_stimulus_artifact(
    stim_mA: torch.Tensor,
    time_ms: torch.Tensor,
    config: RecordingConfig,
    gen: torch.Generator,
) -> torch.Tensor:
    """Generate stimulus-proportional artifact pulse and slow RC polarization tail (mV)."""
    device = stim_mA.device
    n_stim = stim_mA.numel()
    n_samp = time_ms.numel()

    t_pos = torch.clamp(time_ms, min=0.0)
    active = (time_ms >= 0.0).to(torch.float32)

    # Pulse in raw G1-G2 voltage is negative (points upward in negative-up display) and decays cleanly by ~1.8 ms.
    tau_pulse = 0.15
    pulse_shape = active * (t_pos / tau_pulse) * torch.exp(1.0 - t_pos / tau_pulse)
    # Slow opposite-polarity polarization recovery tail (positive in raw voltage -> negative below baseline).
    tail_shape = active * (1.0 - torch.exp(-t_pos / 0.7)) * torch.exp(-t_pos / config.artifact_tail_tau_ms)

    # Tiny per-sweep variation (~3%) in electrode polarization coupling.
    jitter = 1.0 + 0.03 * torch.randn(n_stim, generator=gen, device=device, dtype=torch.float32)
    pulse_amp = stim_mA * config.artifact_peak_mV_per_mA * jitter
    tail_amp = stim_mA * config.artifact_tail_mV_per_mA * jitter

    artifact = -pulse_amp.unsqueeze(1) * pulse_shape.unsqueeze(0) + tail_amp.unsqueeze(1) * tail_shape.unsqueeze(0)
    if config.artifact_clip_mV > 0.0:
        artifact = torch.clamp(artifact, min=-config.artifact_clip_mV, max=config.artifact_clip_mV)
    return artifact


def synthesize_colored_baseline_noise(
    n_stimuli: int,
    n_samples: int,
    fs_hz: int,
    config: RecordingConfig,
    device: torch.device,
    gen: torch.Generator,
) -> torch.Tensor:
    """Synthesize 1/f low-frequency drift, 60 Hz hum, hardware tone, and white noise (mV)."""
    noise_uV = torch.zeros((n_stimuli, n_samples), device=device, dtype=torch.float32)

    # 1. Colored 1/f wander (< 45 Hz) using bucketed FFT shapes so cuFFT never leaks plans.
    if config.drift_rms_uV > 0.0 and n_stimuli > 0:
        batch_pad = ((n_stimuli + 127) // 128) * 128
        base_pad = int(round(0.5 * fs_hz))
        n_pad = base_pad if n_samples <= base_pad else ((n_samples + 1023) // 1024) * 1024
        white_spec = torch.randn((batch_pad, n_pad), generator=gen, device=device, dtype=torch.float32)
        spec = torch.fft.rfft(white_spec, dim=1)
        freqs = torch.fft.rfftfreq(n_pad, d=1.0 / float(fs_hz)).to(device)
        weight = torch.where(
            (freqs >= 1.5) & (freqs <= 45.0),
            1.0 / torch.pow(torch.clamp(freqs, min=1.5), 1.05),
            torch.zeros_like(freqs),
        )
        colored_full = torch.fft.irfft(spec * weight.unsqueeze(0), n=n_pad, dim=1)[:n_stimuli]
        col_rms = torch.sqrt(torch.mean(colored_full * colored_full, dim=1, keepdim=True) + 1e-12)
        colored = colored_full[:, :n_samples] * (config.drift_rms_uV / col_rms)
        noise_uV = noise_uV + colored

    t_s = torch.arange(n_samples, device=device, dtype=torch.float32) / float(fs_hz)

    # 2. Random-phase 60 Hz powerline hum (+ subtle 180 Hz harmonic).
    if config.hum60_rms_uV > 0.0:
        ph1 = 2.0 * math.pi * torch.rand(n_stimuli, 1, generator=gen, device=device, dtype=torch.float32)
        ph3 = 2.0 * math.pi * torch.rand(n_stimuli, 1, generator=gen, device=device, dtype=torch.float32)
        amp60 = config.hum60_rms_uV * math.sqrt(2.0)
        hum = amp60 * torch.sin(2.0 * math.pi * 60.0 * t_s.unsqueeze(0) + ph1)
        hum = hum + 0.25 * amp60 * torch.sin(2.0 * math.pi * 180.0 * t_s.unsqueeze(0) + ph3)
        noise_uV = noise_uV + hum

    # 3. Subtle narrowband hardware tone observed in QTG recordings (~1775 Hz).
    if config.hf_tone_rms_uV > 0.0 and config.hf_tone_hz > 0.0:
        ph_hf = 2.0 * math.pi * torch.rand(n_stimuli, 1, generator=gen, device=device, dtype=torch.float32)
        amp_hf = config.hf_tone_rms_uV * math.sqrt(2.0)
        noise_uV = noise_uV + amp_hf * torch.sin(2.0 * math.pi * config.hf_tone_hz * t_s.unsqueeze(0) + ph_hf)

    # 4. Broadband thermal / amplifier noise.
    if config.white_rms_uV > 0.0:
        noise_uV = noise_uV + (
            torch.randn((n_stimuli, n_samples), generator=gen, device=device, dtype=torch.float32)
            * config.white_rms_uV
        )

    return noise_uV / 1000.0


def synthesize_background_emg(
    n_stimuli: int,
    n_samples: int,
    bt_smups_mV: torch.Tensor,
    config: RecordingConfig,
    gen: torch.Generator,
) -> torch.Tensor:
    """Inject occasional spontaneous voluntary/fasciculation MUAPs across sweeps (mV)."""
    device = bt_smups_mV.device
    bg_mV = torch.zeros((n_stimuli, n_samples), device=device, dtype=torch.float32)
    if config.bg_emg_prob <= 0.0 or bt_smups_mV.shape[0] == 0:
        return bg_mV

    n_units, l_muap = bt_smups_mV.shape
    pool_cap = max(1, int(math.ceil(0.60 * n_units)))
    hits = (torch.rand(n_stimuli, generator=gen, device=device, dtype=torch.float32) < config.bg_emg_prob).nonzero(
        as_tuple=False
    ).flatten()
    if hits.numel() == 0:
        return bg_mV

    n_hits = hits.numel()
    counts = torch.randint(1, config.bg_emg_max_spikes + 1, (n_hits,), generator=gen, device=device)
    total_sp = int(counts.sum().item())

    sweep_idx = torch.repeat_interleave(hits, counts)
    unit_idx = torch.randint(0, pool_cap, (total_sp,), generator=gen, device=device)
    onset = torch.randint(-l_muap // 2, n_samples, (total_sp,), generator=gen, device=device)
    amp_scale = 0.5 + 0.7 * torch.rand(total_sp, generator=gen, device=device, dtype=torch.float32)

    tau = torch.arange(l_muap, device=device, dtype=torch.int64).unsqueeze(0)
    cols = onset.unsqueeze(1) + tau
    valid = (cols >= 0) & (cols < n_samples)
    vals = bt_smups_mV[unit_idx] * amp_scale.unsqueeze(1)

    rows = sweep_idx.unsqueeze(1).expand_as(cols)[valid]
    cols_v = cols[valid]
    vals_v = vals[valid]
    bg_mV.index_put_((rows, cols_v), vals_v, accumulate=True)
    return bg_mV


def synthesize_evoked_noise(
    clean_waveforms_mV: torch.Tensor, config: RecordingConfig, gen: torch.Generator
) -> torch.Tensor:
    """Return a per-pulse scale factor (n_stim, 1) that adds slowly wandering noise to every response."""
    device = clean_waveforms_mV.device
    n_stim = clean_waveforms_mV.shape[0]
    peak_mV = torch.clamp((-clean_waveforms_mV).max(dim=1).values, min=1e-4)

    # First-order autoregressive sequence with unit variance.
    rho = float(config.evoked_noise_corr)
    lag = torch.arange(n_stim, device=device).unsqueeze(1) - torch.arange(n_stim, device=device).unsqueeze(0)
    weights = torch.where(lag >= 0, torch.pow(torch.tensor(rho, device=device), lag.clamp(min=0)), 0.0)
    weights[:, 1:] *= math.sqrt(1.0 - rho * rho)
    wander = weights @ torch.randn(n_stim, generator=gen, device=device, dtype=torch.float32)

    # The cap keeps the smallest responses from being swamped, so silent pulses stay silent.
    return torch.clamp(1.0 + config.evoked_noise_uV / 1000.0 * wander / peak_mV, min=0.5, max=1.5).unsqueeze(1)


def apply_recording_layer(
    clean_waveforms_mV: torch.Tensor,
    stim_mA: torch.Tensor,
    time_ms: torch.Tensor,
    bt_smups_mV: torch.Tensor,
    fs_hz: int,
    config: RecordingConfig = RecordingConfig(),
) -> tuple[torch.Tensor, dict[str, float]]:
    """Transform ideal volume-conducted CMAPs into realistic Qtrac-style recordings."""
    device = clean_waveforms_mV.device
    n_stim, n_samp = clean_waveforms_mV.shape
    gen = torch.Generator(device=device)
    gen.manual_seed(config.seed + 700)

    if config.twitch_jitter_rel > 0.0:
        twitch_scale = torch.clamp(
            1.0 + config.twitch_jitter_rel * torch.randn((n_stim, 1), generator=gen, device=device, dtype=torch.float32),
            min=0.85,
            max=1.15,
        )
        evoked = clean_waveforms_mV * twitch_scale
    else:
        evoked = clean_waveforms_mV
    if config.evoked_noise_uV > 0.0:
        evoked = evoked * synthesize_evoked_noise(clean_waveforms_mV, config, gen)

    if config.scan_drift_amp > 0.0 and n_stim > 4:
        phase = 2.0 * math.pi * float(torch.rand(1, generator=gen, device=device, dtype=torch.float32).item())
        dir_sign = -1.0 if float(torch.rand(1, generator=gen, device=device, dtype=torch.float32).item()) < 0.65 else 1.0
        # Real Qtrac scans step descending (ceiling -> floor), while arrays are stored ascending (floor -> ceiling).
        t_acq = (
            torch.linspace(1.0, 0.0, n_stim, device=device, dtype=torch.float32)
            if config.descending_scan_drift
            else torch.linspace(0.0, 1.0, n_stim, device=device, dtype=torch.float32)
        )
        drift_wave = 0.65 * torch.sin(math.pi * t_acq + phase) + 0.35 * dir_sign * (2.0 * t_acq - 1.0)
        drift_env = (1.0 + config.scan_drift_amp * drift_wave).unsqueeze(1)
        evoked = evoked * torch.clamp(drift_env, min=0.80, max=1.20)

    recorded = apply_electrode_smoothing(evoked, fs_hz=fs_hz, sigma_ms=config.elec_smooth_sigma_ms)
    recorded = apply_ac_highpass(recorded, fs_hz=fs_hz, cutoff_hz=config.hp_cutoff_hz)

    artifact_peak_mV = 0.0
    if config.include_stim_artifact:
        art = synthesize_stimulus_artifact(stim_mA, time_ms, config, gen)
        artifact_peak_mV = float(art.abs().max().item())
        recorded = recorded + art

    recorded = recorded + synthesize_colored_baseline_noise(n_stim, n_samp, fs_hz, config, device, gen)
    recorded = recorded + synthesize_background_emg(n_stim, n_samp, bt_smups_mV, config, gen)

    if config.quantize_uV > 0.0:
        step_mV = config.quantize_uV / 1000.0
        recorded = torch.round(recorded / step_mV) * step_mV

    # Baseline-zero each trace over [-5.0 ms, -0.5 ms] matching Qtrac convention.
    zero_mask = (time_ms >= -5.0) & (time_ms <= -0.5)
    if zero_mask.any():
        baselines = recorded[:, zero_mask].mean(dim=1, keepdim=True)
        recorded = recorded - baselines

    # Pre-stimulus resting diagnostics (in uV)
    pre_mask = time_ms < -0.5
    if pre_mask.any():
        pre_uV = recorded[:, pre_mask] * 1000.0
        pre_uV = pre_uV - pre_uV.mean(dim=1, keepdim=True)
        pre_rms = torch.sqrt(torch.mean(pre_uV * pre_uV, dim=1))
        pre_p2p = pre_uV.max(dim=1).values - pre_uV.min(dim=1).values
        pre_rms_med = float(torch.median(pre_rms).item())
        pre_rms_p95 = float(torch.quantile(pre_rms, 0.95).item())
        pre_p2p_med = float(torch.median(pre_p2p).item())
    else:
        pre_rms_med = pre_rms_p95 = pre_p2p_med = 0.0

    return recorded, {
        "pre_rms_med_uV": round(pre_rms_med, 1),
        "pre_rms_p95_uV": round(pre_rms_p95, 1),
        "pre_p2p_med_uV": round(pre_p2p_med, 1),
        "artifact_peak_mV": round(artifact_peak_mV, 2),
    }
