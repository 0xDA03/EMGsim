"""Conductance-based spinal alpha-motoneuron soma simulator (PyTorch + NVIDIA Warp)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import time

import torch
import warp as wp

from .device import device_summary, get_device
from .io import save_run


@dataclass(frozen=True)
class SomaParams:
    """Biophysical parameters for a single-compartment spinal alpha-motoneuron soma.

    Units:
        C_m: uF / cm^2
        area_cm2: cm^2 (1e-3 cm^2 gives R_in = 1 / (g_L * area) = 2.0 MOhm,
                        so 1 nA injected current equals 1 uA / cm^2)
        g_*: mS / cm^2
        E_*: mV
        tau_ahp_ms: ms
    """

    C_m: float = 1.0
    area_cm2: float = 1e-3
    g_L: float = 0.5
    E_L: float = -70.0
    g_Na: float = 120.0
    E_Na: float = 50.0
    g_Kf: float = 100.0
    E_K: float = -80.0
    g_Ks: float = 7.0
    tau_ahp_ms: float = 50.0


@wp.kernel
def integrate_soma_kernel(
    I_nA: wp.array2d(dtype=float),
    area_cm2: wp.array(dtype=float),
    g_Ks_arr: wp.array(dtype=float),
    tau_ahp_arr: wp.array(dtype=float),
    C_m: float,
    g_L: float,
    E_L: float,
    g_Na: float,
    E_Na: float,
    g_Kf: float,
    E_K: float,
    dt_ms: float,
    substeps: int,
    n_samples: int,
    V_out: wp.array2d(dtype=float),
    g_ks_out: wp.array2d(dtype=float),
):
    """Integrate N motoneuron somas in parallel using Rush-Larsen exponential Euler."""
    i = wp.tid()

    area = area_cm2[i]
    g_ks_max = g_Ks_arr[i]
    beta_q = 1.0 / tau_ahp_arr[i]
    current_scale = 1.0 / (area * 1000.0)  # nA -> uA / cm^2

    V = E_L
    m = 1.0 / (1.0 + wp.exp(-(V + 35.0) / 7.8))
    h = 1.0 / (1.0 + wp.exp((V + 55.0) / 7.0))
    n = 1.0 / (1.0 + wp.exp(-(V + 28.0) / 15.0))
    q = float(0.0)

    for t_idx in range(n_samples):
        I_density = I_nA[i, t_idx] * current_scale
        for _ in range(substeps):
            m_inf = 1.0 / (1.0 + wp.exp(-(V + 35.0) / 7.8))
            tau_m = 0.1 + 0.4 / (wp.exp((V + 35.0) / 15.0) + wp.exp(-(V + 35.0) / 15.0))
            h_inf = 1.0 / (1.0 + wp.exp((V + 55.0) / 7.0))
            tau_h = 30.0 / (wp.exp((V + 50.0) / 15.0) + wp.exp(-(V + 50.0) / 16.0))
            n_inf = 1.0 / (1.0 + wp.exp(-(V + 28.0) / 15.0))
            tau_n = 7.0 / (wp.exp((V + 40.0) / 40.0) + wp.exp(-(V + 40.0) / 50.0))

            alpha_q = 0.35 / (1.0 + wp.exp(-(V + 10.0) / 5.0))
            q_inf = alpha_q / (alpha_q + beta_q)
            tau_q = 1.0 / (alpha_q + beta_q)

            m = m_inf + (m - m_inf) * wp.exp(-dt_ms / tau_m)
            h = h_inf + (h - h_inf) * wp.exp(-dt_ms / tau_h)
            n = n_inf + (n - n_inf) * wp.exp(-dt_ms / tau_n)
            q = q_inf + (q - q_inf) * wp.exp(-dt_ms / tau_q)

            g_na = g_Na * m * m * m * h
            g_kf = g_Kf * n * n * n * n
            g_ks = g_ks_max * q
            g_tot = g_L + g_na + g_kf + g_ks

            V_inf = (g_L * E_L + g_na * E_Na + (g_kf + g_ks) * E_K + I_density) / g_tot
            V = V_inf + (V - V_inf) * wp.exp(-dt_ms * g_tot / C_m)

        V_out[i, t_idx] = V
        g_ks_out[i, t_idx] = g_ks_max * q


def _warp_device_for(torch_device: torch.device) -> str:
    """Map a PyTorch device to the matching Warp device string."""
    if torch_device.type == "cuda":
        idx = torch_device.index if torch_device.index is not None else torch.cuda.current_device()
        return f"cuda:{idx}"
    return "cpu"


def _resolve_param_array(
    value: torch.Tensor | None,
    default_scalar: float,
    n_neurons: int,
    device: torch.device,
    name: str,
) -> torch.Tensor:
    """Resolve an optional per-neuron 1D tensor or broadcast a scalar default."""
    if value is None:
        return torch.full((n_neurons,), default_scalar, dtype=torch.float32, device=device)
    if value.shape != (n_neurons,):
        raise ValueError(f"Expected {name} shape ({n_neurons},), got {tuple(value.shape)}")
    return value.to(dtype=torch.float32, device=device).contiguous()


def simulate_soma(
    I_nA: torch.Tensor,
    fs_hz: int = 10_000,
    substeps: int = 2,
    params: SomaParams = SomaParams(),
    area_cm2: torch.Tensor | None = None,
    g_Ks: torch.Tensor | None = None,
    tau_ahp_ms: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate one or more conductance-based alpha-motoneuron somas.

    Args:
        I_nA: Injected synaptic current in nA, shape (T,) or (N, T).
        fs_hz: Recording sampling rate in Hz (default 10,000 Hz).
        substeps: ODE substeps per recorded sample (substeps=2 gives dt=0.05 ms at 10 kHz).
        params: Biophysical soma parameters (used as defaults when per-neuron tensors are None).
        area_cm2: Optional per-neuron soma surface area tensor of shape (N,).
        g_Ks: Optional per-neuron max slow AHP conductance tensor of shape (N,).
        tau_ahp_ms: Optional per-neuron slow AHP decay time constant tensor of shape (N,).

    Returns:
        Tuple of (V_mV, g_ks_mS_cm2) tensors with the same shape as I_nA.
    """
    squeeze_out = I_nA.ndim == 1
    if squeeze_out:
        I_2d = I_nA.unsqueeze(0)
    elif I_nA.ndim == 2:
        I_2d = I_nA
    else:
        raise ValueError(f"Expected 1D or 2D I_nA tensor, got shape {tuple(I_nA.shape)}")

    I_2d = I_2d.to(dtype=torch.float32).contiguous()
    n_neurons, n_samples = I_2d.shape
    device = I_2d.device
    dt_ms = (1000.0 / float(fs_hz)) / float(substeps)

    area_arr = _resolve_param_array(area_cm2, params.area_cm2, n_neurons, device, "area_cm2")
    g_ks_arr = _resolve_param_array(g_Ks, params.g_Ks, n_neurons, device, "g_Ks")
    tau_ahp_arr = _resolve_param_array(tau_ahp_ms, params.tau_ahp_ms, n_neurons, device, "tau_ahp_ms")

    V_out = torch.empty((n_neurons, n_samples), dtype=torch.float32, device=device)
    g_ks_out = torch.empty((n_neurons, n_samples), dtype=torch.float32, device=device)

    wp.init()
    wp_dev = _warp_device_for(device)
    wp.launch(
        kernel=integrate_soma_kernel,
        dim=n_neurons,
        inputs=[
            wp.from_torch(I_2d),
            wp.from_torch(area_arr),
            wp.from_torch(g_ks_arr),
            wp.from_torch(tau_ahp_arr),
            float(params.C_m),
            float(params.g_L),
            float(params.E_L),
            float(params.g_Na),
            float(params.E_Na),
            float(params.g_Kf),
            float(params.E_K),
            float(dt_ms),
            int(substeps),
            int(n_samples),
        ],
        outputs=[
            wp.from_torch(V_out),
            wp.from_torch(g_ks_out),
        ],
        device=wp_dev,
    )
    wp.synchronize_device(wp_dev)

    if squeeze_out:
        return V_out.squeeze(0), g_ks_out.squeeze(0)
    return V_out, g_ks_out


def make_trapezoid_current(
    duration_s: float = 1.5,
    fs_hz: int = 10_000,
    peak_nA: float = 22.0,
    t_rest_pre: float = 0.15,
    t_ramp_up: float = 0.40,
    t_hold: float = 0.40,
    t_ramp_down: float = 0.40,
    noise_std_nA: float = 0.0,
    device: torch.device | str = "cpu",
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a ramp-and-hold (trapezoid) synaptic drive waveform in nA."""
    n_samples = int(round(duration_s * fs_hz))
    t_s = torch.arange(n_samples, device=device, dtype=torch.float32) / float(fs_hz)
    I_nA = torch.zeros_like(t_s)

    t1 = t_rest_pre
    t2 = t1 + t_ramp_up
    t3 = t2 + t_hold
    t4 = t3 + t_ramp_down

    if t_ramp_up > 0:
        mask_up = (t_s >= t1) & (t_s < t2)
        I_nA[mask_up] = peak_nA * (t_s[mask_up] - t1) / t_ramp_up
    mask_hold = (t_s >= t2) & (t_s < t3)
    I_nA[mask_hold] = peak_nA
    if t_ramp_down > 0:
        mask_down = (t_s >= t3) & (t_s < t4)
        I_nA[mask_down] = peak_nA * (t4 - t_s[mask_down]) / t_ramp_down

    if noise_std_nA > 0.0:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)
        noise = torch.randn(n_samples, generator=gen, device=device, dtype=torch.float32) * noise_std_nA
        I_nA = torch.clamp(I_nA + noise, min=0.0)

    return t_s, I_nA


def detect_spikes(
    V_mV: torch.Tensor,
    fs_hz: int,
    threshold_mV: float = 0.0,
) -> torch.Tensor:
    """Return sample indices of upward threshold crossings in V_mV."""
    del fs_hz  # kept in signature for consistent API with time-domain helpers
    crossings = (V_mV[:-1] < threshold_mV) & (V_mV[1:] >= threshold_mV)
    return crossings.nonzero(as_tuple=False).flatten() + 1


def instantaneous_firing_rate(
    spike_indices: torch.Tensor,
    n_samples: int,
    fs_hz: int,
) -> torch.Tensor:
    """Compute piecewise-constant instantaneous firing rate (Hz) across ISIs."""
    rate = torch.zeros(n_samples, dtype=torch.float32, device=spike_indices.device)
    if spike_indices.numel() < 2:
        return rate

    idx_list = spike_indices.tolist()
    for i0, i1 in zip(idx_list[:-1], idx_list[1:]):
        dt_s = (i1 - i0) / float(fs_hz)
        if dt_s > 0.0:
            rate[i0:i1] = 1.0 / dt_s
    return rate


def main() -> None:
    """Run Step 1 single-motoneuron simulation at 10 kHz and export to runs/latest."""
    parser = argparse.ArgumentParser(description="Simulate a single conductance-based spinal alpha-motoneuron.")
    parser.add_argument("--peak-nA", type=float, default=22.0, help="Peak trapezoid synaptic current (nA)")
    parser.add_argument("--tau-ahp", type=float, default=50.0, help="Slow AHP decay time constant (ms)")
    parser.add_argument("--g-ks", type=float, default=7.0, help="Max slow AHP conductance (mS/cm^2)")
    parser.add_argument("--noise", type=float, default=0.0, help="Gaussian synaptic noise std (nA)")
    parser.add_argument("--duration", type=float, default=1.5, help="Simulation duration (s)")
    parser.add_argument("--fs", type=int, default=10_000, help="Recording sampling rate (Hz)")
    args = parser.parse_args()

    device = get_device(prefer_cuda=True)
    dev_info = device_summary(device)
    params = SomaParams(g_Ks=args.g_ks, tau_ahp_ms=args.tau_ahp)

    t_s, I_nA = make_trapezoid_current(
        duration_s=args.duration,
        fs_hz=args.fs,
        peak_nA=args.peak_nA,
        noise_std_nA=args.noise,
        device=device,
    )

    # Warm up Warp CUDA compilation/launch once before timing.
    _ = simulate_soma(I_nA[:100], fs_hz=args.fs, substeps=2, params=params)

    t0 = time.perf_counter()
    V_mV, g_ks = simulate_soma(I_nA, fs_hz=args.fs, substeps=2, params=params)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    spike_idx = detect_spikes(V_mV, fs_hz=args.fs, threshold_mV=0.0)
    ifr_hz = instantaneous_firing_rate(spike_idx, n_samples=t_s.numel(), fs_hz=args.fs)

    signals = torch.stack([I_nA, V_mV, g_ks, ifr_hz], dim=0)

    n_spikes = int(spike_idx.numel())
    g_ks_max_obs = float(g_ks.max().item())
    max_rate = float(ifr_hz.max().item())
    v_min = float(V_mV.min().item())
    v_max = float(V_mV.max().item())

    if n_spikes >= 1:
        i_rec = int(spike_idx[0].item())
        i_derec = int(spike_idx[-1].item())
        t_rec = float(t_s[i_rec].item())
        I_rec = float(I_nA[i_rec].item())
        t_derec = float(t_s[i_derec].item())
        I_derec = float(I_nA[i_derec].item())
    else:
        t_rec = I_rec = t_derec = I_derec = 0.0

    if n_spikes >= 2:
        isis_s = torch.diff(spike_idx.to(torch.float32)) / float(args.fs)
        rates = 1.0 / isis_s
        min_rate = float(rates.min().item())
        mean_rate = float(rates.mean().item())
    else:
        min_rate = mean_rate = 0.0

    summary = {
        "n_spikes": n_spikes,
        "recruit_time_s": round(t_rec, 4),
        "recruit_current_nA": round(I_rec, 3),
        "derecruit_time_s": round(t_derec, 4),
        "derecruit_current_nA": round(I_derec, 3),
        "min_rate_hz": round(min_rate, 2),
        "mean_rate_hz": round(mean_rate, 2),
        "max_rate_hz": round(max_rate, 2),
        "v_rest_mV": round(float(V_mV[0].item()), 2),
        "v_ahp_min_mV": round(v_min, 2),
        "v_peak_mV": round(v_max, 2),
    }

    run_dir = Path("runs") / "latest"
    manifest = {
        "run_name": "Step 1 — Single Alpha-Motoneuron (HH + Slow AHP)",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fs_hz": args.fs,
        "duration_s": args.duration,
        "n_samples": int(t_s.numel()),
        "compute_ms": round(elapsed_ms, 3),
        "device": dev_info,
        "summary": summary,
        "channels": [
            {
                "name": "Synaptic Current (I_syn)",
                "unit": "nA",
                "color": "#fbbf24",
                "ylim": [0.0, round(max(25.0, args.peak_nA * 1.15), 2)],
            },
            {
                "name": "Membrane Potential (V_m)",
                "unit": "mV",
                "color": "#38bdf8",
                "ylim": [-85.0, 50.0],
            },
            {
                "name": "Slow AHP Conductance (g_Ks)",
                "unit": "mS/cm²",
                "color": "#34d399",
                "ylim": [0.0, round(max(2.5, g_ks_max_obs * 1.15), 2)],
            },
            {
                "name": "Instantaneous Firing Rate",
                "unit": "Hz",
                "color": "#f472b6",
                "ylim": [0.0, round(max(25.0, max_rate * 1.2), 2)],
            },
        ],
    }

    out_path = save_run(
        run_dir,
        manifest,
        {
            "time": t_s,
            "signals": signals,
            "spike_indices": spike_idx.to(torch.int32),
        },
    )

    gpu_label = dev_info.get("gpu_name", dev_info["device"])
    print(f"Device: {gpu_label} ({dev_info['device']})")
    print(f"Kernel compute time: {elapsed_ms:.3f} ms ({args.fs} Hz, {t_s.numel()} samples)")
    print(f"Spikes: {n_spikes}")
    if n_spikes >= 1:
        print(f"  Recruitment:   t = {t_rec:.4f} s  (I = {I_rec:.2f} nA)")
        print(f"  Derecruitment: t = {t_derec:.4f} s  (I = {I_derec:.2f} nA)")
    if n_spikes >= 2:
        print(f"  Firing rate:   min = {min_rate:.1f} Hz | mean = {mean_rate:.1f} Hz | max = {max_rate:.1f} Hz")
    print(f"Membrane voltage: V_rest = {V_mV[0].item():.2f} mV | V_ahp_min = {v_min:.2f} mV | V_peak = {v_max:.2f} mV")
    print(f"Saved run to: {out_path.resolve()}")
    print("Click 'Reload Run' in your browser viewer to inspect the traces.")


if __name__ == "__main__":
    main()
