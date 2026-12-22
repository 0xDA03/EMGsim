import { createNerveScene } from "./scene3d.js";

const RUN_BASE = "../runs/latest";
const DEFAULT_COLORS = ["#38bdf8", "#34d399", "#f472b6", "#fbbf24", "#a78bfa", "#fb7185"];

const els = {
  runTitle: document.getElementById("run-title"),
  deviceBadge: document.getElementById("device-badge"),
  fsBadge: document.getElementById("fs-badge"),
  durationBadge: document.getElementById("duration-badge"),
  reloadBtn: document.getElementById("reload-btn"),
  resetViewBtn: document.getElementById("reset-view-btn"),
  channelToggles: document.getElementById("channel-toggles"),
  canvas: document.getElementById("signal-canvas"),
  emptyState: document.getElementById("empty-state"),
  emptyMessage: document.getElementById("empty-message"),
  cursorTime: document.getElementById("cursor-time"),
  cursorValues: document.getElementById("cursor-values"),
  viewModeGroup: document.getElementById("view-mode-group"),
  playbackBar: document.getElementById("playback-bar"),
  playBtn: document.getElementById("play-btn"),
  stimStepGroup: document.getElementById("stim-step-group"),
  stepBack10Btn: document.getElementById("step-back10-btn"),
  stepPrevBtn: document.getElementById("step-prev-btn"),
  stepNextBtn: document.getElementById("step-next-btn"),
  stepFwd10Btn: document.getElementById("step-fwd10-btn"),
  speedSelect: document.getElementById("speed-select"),
  timeScrubber: document.getElementById("time-scrubber"),
  playTimeLabel: document.getElementById("play-time-label"),
  resetCamBtn: document.getElementById("reset-cam-btn"),
  workspace: document.getElementById("workspace"),
  threeMount: document.getElementById("three-mount"),
  hudApCount: document.getElementById("hud-ap-count"),
  hudSub: document.querySelector(".hud-sub"),
};

const ctx = els.canvas.getContext("2d");

const state = {
  manifest: null,
  time: null,
  signals: null,
  nChannels: 0,
  nSamples: 0,
  visible: [],
  raster: null,
  spikeUnit: null,
  spikeSample: null,
  nmjSample: null,
  unitType: null,
  showRaster: true,
  has3D: false,
  hasFibers: false,
  showFibers: true,
  hasSprouts: false,
  highlightSprouts: true,
  isCmapScan: false,
  cmap: null,
  hasRetest: false,
  retestMode: "both", // "v1" | "v2" | "both"
  cmapAutoScale: false,
  cmapNegUp: true,
  stimIdx: 0,
  stimFloat: 0,
  cmapScanBox: null,
  viewMode: "split",
  playTime: 0,
  isPlaying: false,
  speed: parseFloat(els.speedSelect?.value || "0.02"),
  tMin: 0,
  tMax: 1,
  viewStart: 0,
  viewEnd: 1,
  hoverX: null,
  hoverY: null,
  isDragging: false,
  dragMoved: false,
  dragStartX: 0,
  dragViewStart: 0,
  dragViewEnd: 1,
};

let scene3dController = null;

function getActiveCmapVisit() {
  const cm = state.cmap;
  if (!cm) return null;
  if (state.hasRetest && state.retestMode === "v2" && cm.v2) {
    return cm.v2;
  }
  return cm;
}

function updateRetestHudSub() {
  if (!els.hudSub || !state.manifest?.cmap_scan) return;
  const rt = state.manifest.retest;
  if (!state.hasRetest || !rt) {
    els.hudSub.textContent = `${state.manifest.cmap_scan.full_name} — Cathode (amber) → Nerve → Muscle → Belly–Tendon (G1–G2)`;
    return;
  }
  const fmt2 = (arr) => (Array.isArray(arr) ? `(${arr[0] >= 0 ? "+" : ""}${arr[0]}, ${arr[1] >= 0 ? "+" : ""}${arr[1]})` : "—");
  const fmt3 = (arr) =>
    Array.isArray(arr)
      ? `(${arr[0] >= 0 ? "+" : ""}${arr[0]}, ${arr[1] >= 0 ? "+" : ""}${arr[1]}, ${arr[2] >= 0 ? "+" : ""}${arr[2]})`
      : "—";
  if (state.retestMode === "v1") {
    els.hudSub.textContent =
      `Visit 1 (Cyan) | G1 Δxz=${fmt2(rt.v1_g1_offset_xz_mm)} mm · G2 Δxz=${fmt2(rt.v1_g2_offset_xz_mm)} mm · Cathode Δ=${fmt3(rt.v1_cathode_offset_xyz_mm)} mm · σr=${rt.v1_sigma_r_S_m} S/m`;
  } else if (state.retestMode === "v2") {
    els.hudSub.textContent =
      `Visit 2 (Pink) | G1 Δxz=${fmt2(rt.v2_g1_offset_xz_mm)} mm · G2 Δxz=${fmt2(rt.v2_g2_offset_xz_mm)} mm · Cathode Δ=${fmt3(rt.v2_cathode_offset_xyz_mm)} mm · σr=${rt.v2_sigma_r_S_m} S/m`;
  } else {
    const dxG1 = (rt.v2_g1_offset_xz_mm[0] - rt.v1_g1_offset_xz_mm[0]).toFixed(1);
    const dzG1 = (rt.v2_g1_offset_xz_mm[1] - rt.v1_g1_offset_xz_mm[1]).toFixed(1);
    const dxC = (rt.v2_cathode_offset_xyz_mm[0] - rt.v1_cathode_offset_xyz_mm[0]).toFixed(1);
    const dyC = (rt.v2_cathode_offset_xyz_mm[1] - rt.v1_cathode_offset_xyz_mm[1]).toFixed(1);
    const dzC = (rt.v2_cathode_offset_xyz_mm[2] - rt.v1_cathode_offset_xyz_mm[2]).toFixed(1);
    els.hudSub.textContent =
      `V1 (Cyan/Amber) vs V2 (Pink) | G1 shift=(${dxG1}, ${dzG1}) mm · Cathode shift=(${dxC}, ${dyC}, ${dzC}) mm · ΔPeak=${rt.peak_shift_pct >= 0 ? "+" : ""}${rt.peak_shift_pct}% · ΔS50=${rt.s50_shift_pct >= 0 ? "+" : ""}${rt.s50_shift_pct}%`;
  }
}

function updateHudText(stats) {
  if (state.isCmapScan && state.cmap) {
    const v = getActiveCmapVisit();
    const s = Math.min(v.nStimuli - 1, Math.max(0, state.stimIdx));
    const stim = v.stimMA[s];
    const neg = v.negPeakMV[s];
    const tag = state.hasRetest ? (state.retestMode === "v2" ? "[V2] " : state.retestMode === "v1" ? "[V1] " : "[V1+V2] ") : "";
    els.hudApCount.textContent =
      `${tag}Stim #${s + 1} (${stim.toFixed(2)} mA)  |  Recruited: ${stats.activeUnits}/${state.cmap.nUnits} MUs  |  CMAP: ${neg.toFixed(2)} mV`;
    return;
  }
  if (state.hasFibers) {
    els.hudApCount.textContent =
      `Nerve APs: ${stats.inFlightCount}  |  NMJ: ${stats.nmjFlashCount}  |  Muscle waves: ${stats.muscleWaveCount}`;
  } else {
    els.hudApCount.textContent = `In-flight APs: ${stats.inFlightCount}  |  NMJ flashes: ${stats.nmjFlashCount}`;
  }
}

function ensureScene3D() {
  if (!scene3dController) {
    scene3dController = createNerveScene(els.threeMount);
    scene3dController.startRenderLoop((dtRealSec) => {
      if (!state.has3D) return;
      if (state.isCmapScan && state.cmap) {
        const v = getActiveCmapVisit();
        if (state.isPlaying) {
          state.stimFloat += dtRealSec * state.speed * 3000;
          if (state.stimFloat >= v.nStimuli) {
            state.stimFloat = 0;
          }
          state.stimIdx = Math.min(v.nStimuli - 1, Math.max(0, Math.floor(state.stimFloat)));
          syncPlaybackUI();
          draw();
        }
        const s = Math.min(v.nStimuli - 1, Math.max(0, state.stimIdx));
        const stats = scene3dController.updateStimulus(
          s,
          v.firedMask || state.cmap.firedMask,
          state.cmap.nUnits,
          v.negPeakMV[s],
          v.maxNegPeakMV
        );
        updateHudText(stats);
        return;
      }
      if (!state.time) return;
      if (state.isPlaying) {
        state.playTime += dtRealSec * state.speed;
        if (state.playTime > state.tMax) {
          state.playTime = state.tMin;
        }
        syncPlaybackUI();
        draw();
      }
      const stats = scene3dController.updateTime(state.playTime);
      updateHudText(stats);
    });
  }
  return scene3dController;
}

function setViewMode(mode) {
  state.viewMode = mode;
  els.workspace.classList.remove("mode-split", "mode-2d", "mode-3d");
  els.workspace.classList.add(`mode-${mode}`);
  els.viewModeGroup.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === mode);
  });
  requestAnimationFrame(() => {
    resizeCanvas();
    if (scene3dController && mode !== "2d") {
      scene3dController.resize();
    }
  });
}

function setPlaying(playing) {
  state.isPlaying = playing;
  els.playBtn.textContent = playing ? "Pause" : "Play";
}

function syncPlaybackUI() {
  if (state.isCmapScan && state.cmap) {
    const v = getActiveCmapVisit();
    const s = Math.min(v.nStimuli - 1, Math.max(0, state.stimIdx));
    els.timeScrubber.max = String(Math.max(0, v.nStimuli - 1));
    els.timeScrubber.value = String(s);
    const tag = state.hasRetest ? (state.retestMode === "v2" ? "V2 · " : state.retestMode === "v1" ? "V1 · " : "V1+V2 · ") : "";
    els.playTimeLabel.textContent = `${tag}Stim #${s + 1} | ${v.stimMA[s].toFixed(2)} mA`;
    return;
  }
  els.timeScrubber.value = state.playTime.toFixed(4);
  els.playTimeLabel.textContent = `t = ${state.playTime.toFixed(4)} s`;
}

function showEmptyState(message) {
  els.emptyMessage.textContent = message;
  els.emptyState.classList.remove("hidden");
}

function hideEmptyState() {
  els.emptyState.classList.add("hidden");
}

async function fetchBinaryArray(entry) {
  const url = `${RUN_BASE}/${entry.file}?t=${Date.now()}`;
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`Failed to fetch ${entry.file} (${res.status})`);
  }
  const buf = await res.arrayBuffer();
  if (entry.dtype === "int32") {
    return new Int32Array(buf);
  }
  return new Float32Array(buf);
}

function updateHeader() {
  const m = state.manifest;
  els.runTitle.textContent = m.run_name || "EMGsim Run";

  const dev = m.device || {};
  const isCuda = typeof dev.device === "string" && dev.device.startsWith("cuda");
  const devLabel = dev.gpu_name ? `${dev.gpu_name} (${dev.device})` : (dev.device || "unknown");
  els.deviceBadge.textContent = `Device: ${devLabel}`;
  els.deviceBadge.classList.toggle("cuda", isCuda);

  els.fsBadge.textContent = m.fs_hz ? `fs: ${m.fs_hz} Hz` : "fs: —";
  if (state.isCmapScan && state.cmap) {
    els.durationBadge.textContent = `${state.cmap.nStimuli} stims (${m.cmap_scan?.muscle || "CMAP"})`;
  } else {
    els.durationBadge.textContent = m.duration_s ? `Duration: ${m.duration_s} s` : "Duration: —";
  }
}

function buildChannelToggles() {
  els.channelToggles.innerHTML = "";

  if (state.raster) {
    const label = document.createElement("label");
    label.className = "channel-chip";

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = state.showRaster;
    cb.addEventListener("change", () => {
      state.showRaster = cb.checked;
      draw();
    });

    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.backgroundColor = "#e2e8f0";

    const text = document.createElement("span");
    text.textContent = `Spike Raster (${state.raster.n_units} MUs)`;

    label.append(cb, swatch, text);
    els.channelToggles.appendChild(label);
  }

  if (state.hasFibers) {
    const label = document.createElement("label");
    label.className = "channel-chip";

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = state.showFibers;
    cb.addEventListener("change", () => {
      state.showFibers = cb.checked;
      if (scene3dController) scene3dController.setFibersVisible(state.showFibers);
    });

    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.backgroundColor = "#fb7185";

    const text = document.createElement("span");
    text.textContent = `Muscle Fibers (3D)`;

    label.append(cb, swatch, text);
    els.channelToggles.appendChild(label);
  }

  if (state.hasSprouts) {
    const label = document.createElement("label");
    label.className = "channel-chip";

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = state.highlightSprouts;
    cb.addEventListener("change", () => {
      state.highlightSprouts = cb.checked;
      if (scene3dController) scene3dController.setHighlightSprouts(state.highlightSprouts);
    });

    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.backgroundColor = "#fbbf24";

    const text = document.createElement("span");
    text.textContent = "Highlight Sprouts (3D)";

    label.append(cb, swatch, text);
    els.channelToggles.appendChild(label);
  }

  if (state.isCmapScan) {
    const autoLabel = document.createElement("label");
    autoLabel.className = "channel-chip";

    const autoCb = document.createElement("input");
    autoCb.type = "checkbox";
    autoCb.checked = state.cmapAutoScale;
    autoCb.addEventListener("change", () => {
      state.cmapAutoScale = autoCb.checked;
      draw();
    });

    const autoSwatch = document.createElement("span");
    autoSwatch.className = "swatch";
    autoSwatch.style.backgroundColor = "#38bdf8";

    const autoText = document.createElement("span");
    autoText.textContent = "Auto-Scale Evoked CMAP";

    autoLabel.append(autoCb, autoSwatch, autoText);
    els.channelToggles.appendChild(autoLabel);

    const polLabel = document.createElement("label");
    polLabel.className = "channel-chip";

    const polCb = document.createElement("input");
    polCb.type = "checkbox";
    polCb.checked = state.cmapNegUp;
    polCb.addEventListener("change", () => {
      state.cmapNegUp = polCb.checked;
      draw();
    });

    const polSwatch = document.createElement("span");
    polSwatch.className = "swatch";
    polSwatch.style.backgroundColor = "#a78bfa";

    const polText = document.createElement("span");
    polText.textContent = "Negative-Up (Qtrac)";

    polLabel.append(polCb, polSwatch, polText);
    els.channelToggles.appendChild(polLabel);

    if (state.hasRetest) {
      const seg = document.createElement("div");
      seg.className = "segmented";
      seg.setAttribute("role", "group");
      seg.setAttribute("aria-label", "Retest Visit View");

      const modes = [
        ["v1", "Visit 1"],
        ["v2", "Visit 2"],
        ["both", "Both (Overlay)"],
      ];
      for (const [mKey, mLabel] of modes) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "seg-btn" + (state.retestMode === mKey ? " active" : "");
        btn.dataset.visitMode = mKey;
        btn.textContent = mLabel;
        btn.addEventListener("click", () => {
          state.retestMode = mKey;
          seg.querySelectorAll(".seg-btn").forEach((b) => {
            b.classList.toggle("active", b.dataset.visitMode === mKey);
          });
          const v = getActiveCmapVisit();
          state.stimIdx = Math.min(v.nStimuli - 1, Math.max(0, state.stimIdx));
          state.stimFloat = state.stimIdx;
          if (scene3dController) {
            scene3dController.setRetestVisitMode(mKey);
          }
          updateRetestHudSub();
          syncPlaybackUI();
          draw();
        });
        seg.appendChild(btn);
      }
      els.channelToggles.appendChild(seg);
    }
  }

  const channels = state.manifest.channels || [];

  for (let ch = 0; ch < state.nChannels; ch++) {
    const meta = channels[ch] || {};
    const color = meta.color || DEFAULT_COLORS[ch % DEFAULT_COLORS.length];
    const name = meta.name || `Channel ${ch + 1}`;

    const label = document.createElement("label");
    label.className = "channel-chip";

    const cb = document.createElement("input");
    cb.type = "checkbox";
    cb.checked = state.visible[ch];
    cb.addEventListener("change", () => {
      state.visible[ch] = cb.checked;
      draw();
    });

    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.backgroundColor = color;

    const text = document.createElement("span");
    text.textContent = name;

    label.append(cb, swatch, text);
    els.channelToggles.appendChild(label);
  }
}

function resetView() {
  state.viewStart = state.tMin;
  state.viewEnd = state.tMax;
  draw();
}

async function loadRun() {
  try {
    setPlaying(false);
    const manifestUrl = `${RUN_BASE}/manifest.json?t=${Date.now()}`;
    const res = await fetch(manifestUrl, { cache: "no-store" });
    if (!res.ok) {
      showEmptyState(`No run found at runs/latest/manifest.json (HTTP ${res.status}).`);
      return;
    }

    const manifest = await res.json();
    const isCmapScan = Boolean(
      manifest.cmap_scan && manifest.arrays?.stim_mA && manifest.arrays?.cmap_waveforms_mV
    );

    if (isCmapScan) {
      const has3D = Boolean(
        manifest.scene3d &&
          manifest.arrays?.axon_paths &&
          manifest.arrays?.electrode_pos &&
          manifest.arrays?.fired_mask
      );
      const hasFibers = Boolean(
        has3D && manifest.arrays?.fiber_geom && manifest.arrays?.fiber_mu
      );
      const hasSprouts = Boolean(
        hasFibers && manifest.arrays?.fiber_reinnervated
      );
      const hasRetest = Boolean(
        manifest.retest && manifest.arrays?.v2_stim_mA && manifest.arrays?.v2_cmap_neg_peak_mV
      );
      const hasRetestWave = Boolean(
        hasRetest && manifest.arrays?.v2_cmap_time_ms && manifest.arrays?.v2_cmap_waveforms_mV
      );

      const [
        stimMA,
        negPeakMV,
        p2pMV,
        areaMVms,
        scalarSumMV,
        timeMs,
        waveformsMV,
        firedMask,
        axonPathsArr,
        unitTypeArr,
        fiberGeomArr,
        fiberMuArr,
        fiberReinnArr,
        electrodePosArr,
        v2ElectrodePosArr,
        v2StimMA,
        v2NegPeakMV,
        v2P2pMV,
        v2ScalarSumMV,
        v2FiredMask,
        v2TimeMs,
        v2WaveformsMV,
      ] = await Promise.all([
        fetchBinaryArray(manifest.arrays.stim_mA),
        fetchBinaryArray(manifest.arrays.cmap_neg_peak_mV),
        fetchBinaryArray(manifest.arrays.cmap_p2p_mV),
        fetchBinaryArray(manifest.arrays.cmap_area_mV_ms),
        fetchBinaryArray(manifest.arrays.scalar_sum_mV),
        fetchBinaryArray(manifest.arrays.cmap_time_ms),
        fetchBinaryArray(manifest.arrays.cmap_waveforms_mV),
        fetchBinaryArray(manifest.arrays.fired_mask),
        has3D ? fetchBinaryArray(manifest.arrays.axon_paths) : Promise.resolve(null),
        has3D && manifest.arrays?.unit_type ? fetchBinaryArray(manifest.arrays.unit_type) : Promise.resolve(null),
        hasFibers ? fetchBinaryArray(manifest.arrays.fiber_geom) : Promise.resolve(null),
        hasFibers ? fetchBinaryArray(manifest.arrays.fiber_mu) : Promise.resolve(null),
        hasSprouts ? fetchBinaryArray(manifest.arrays.fiber_reinnervated) : Promise.resolve(null),
        has3D ? fetchBinaryArray(manifest.arrays.electrode_pos) : Promise.resolve(null),
        has3D && manifest.arrays?.v2_electrode_pos ? fetchBinaryArray(manifest.arrays.v2_electrode_pos) : Promise.resolve(null),
        hasRetest ? fetchBinaryArray(manifest.arrays.v2_stim_mA) : Promise.resolve(null),
        hasRetest ? fetchBinaryArray(manifest.arrays.v2_cmap_neg_peak_mV) : Promise.resolve(null),
        hasRetest && manifest.arrays?.v2_cmap_p2p_mV ? fetchBinaryArray(manifest.arrays.v2_cmap_p2p_mV) : Promise.resolve(null),
        hasRetest && manifest.arrays?.v2_scalar_sum_mV ? fetchBinaryArray(manifest.arrays.v2_scalar_sum_mV) : Promise.resolve(null),
        hasRetest && manifest.arrays?.v2_fired_mask ? fetchBinaryArray(manifest.arrays.v2_fired_mask) : Promise.resolve(null),
        hasRetestWave ? fetchBinaryArray(manifest.arrays.v2_cmap_time_ms) : Promise.resolve(null),
        hasRetestWave ? fetchBinaryArray(manifest.arrays.v2_cmap_waveforms_mV) : Promise.resolve(null),
      ]);

      const nStimuli = stimMA.length;
      const nWaveSamples = timeMs.length;
      const nUnits = manifest.cmap_scan.n_units || 1;
      let maxNegPeakMV = 0.1;
      let maxScalarMV = 0.1;
      for (let i = 0; i < nStimuli; i++) {
        if (negPeakMV[i] > maxNegPeakMV) maxNegPeakMV = negPeakMV[i];
        if (scalarSumMV[i] > maxScalarMV) maxScalarMV = scalarSumMV[i];
      }
      const artifactEndMs = manifest.cmap_scan.artifact_end_ms ?? 2.2;
      let waveMinMV = -0.1;
      let waveMaxMV = 0.1;
      for (let s = 0; s < nStimuli; s++) {
        const base = s * nWaveSamples;
        for (let i = 0; i < nWaveSamples; i++) {
          const tm = timeMs[i];
          if (tm >= -0.3 && tm < artifactEndMs) continue;
          const v = waveformsMV[base + i];
          if (v < waveMinMV) waveMinMV = v;
          if (v > waveMaxMV) waveMaxMV = v;
        }
      }

      let v2Obj = null;
      if (hasRetest && v2StimMA && v2NegPeakMV) {
        let v2MaxNeg = 0.1;
        let v2MaxScalar = 0.1;
        for (let i = 0; i < v2NegPeakMV.length; i++) {
          if (v2NegPeakMV[i] > v2MaxNeg) v2MaxNeg = v2NegPeakMV[i];
          if (v2ScalarSumMV && v2ScalarSumMV[i] > v2MaxScalar) v2MaxScalar = v2ScalarSumMV[i];
        }
        let v2WaveMin = -0.1;
        let v2WaveMax = 0.1;
        const v2NWave = v2TimeMs ? v2TimeMs.length : 0;
        if (v2WaveformsMV && v2TimeMs && v2NWave > 0) {
          for (let s = 0; s < v2StimMA.length; s++) {
            const base = s * v2NWave;
            for (let i = 0; i < v2NWave; i++) {
              const tm = v2TimeMs[i];
              if (tm >= -0.3 && tm < artifactEndMs) continue;
              const v = v2WaveformsMV[base + i];
              if (v < v2WaveMin) v2WaveMin = v;
              if (v > v2WaveMax) v2WaveMax = v;
            }
          }
        }
        v2Obj = {
          stimMA: v2StimMA,
          negPeakMV: v2NegPeakMV,
          p2pMV: v2P2pMV,
          scalarSumMV: v2ScalarSumMV,
          firedMask: v2FiredMask,
          nStimuli: v2StimMA.length,
          maxNegPeakMV: v2MaxNeg,
          maxPlotMV: Math.max(v2MaxNeg, v2MaxScalar) * 1.1,
          timeMs: v2TimeMs,
          waveformsMV: v2WaveformsMV,
          nWaveSamples: v2NWave,
          waveMinMV: v2WaveMin * 1.12,
          waveMaxMV: v2WaveMax * 1.12,
        };
      }

      state.manifest = manifest;
      state.isCmapScan = true;
      state.hasRetest = Boolean(v2Obj);
      state.retestMode = v2Obj ? "both" : "v1";
      state.cmap = {
        meta: manifest.cmap_scan,
        stimMA,
        negPeakMV,
        p2pMV,
        areaMVms,
        scalarSumMV,
        timeMs,
        waveformsMV,
        firedMask,
        nStimuli,
        nWaveSamples,
        nUnits,
        maxNegPeakMV,
        maxPlotMV: Math.max(maxNegPeakMV, maxScalarMV) * 1.1,
        waveMinMV: waveMinMV * 1.12,
        waveMaxMV: waveMaxMV * 1.12,
        v2: v2Obj,
      };
      state.time = null;
      state.signals = null;
      state.nChannels = 0;
      state.nSamples = 0;
      state.raster = null;
      state.has3D = has3D;
      state.hasFibers = hasFibers;
      state.showFibers = true;
      state.hasSprouts = hasSprouts;
      state.highlightSprouts = true;
      state.stimIdx = Math.floor(nStimuli * 0.52);
      state.stimFloat = state.stimIdx;
      state.hoverX = null;
      state.hoverY = null;

      els.viewModeGroup.classList.toggle("hidden", !has3D);
      els.playbackBar.classList.toggle("hidden", !has3D);
      if (els.stimStepGroup) els.stimStepGroup.classList.remove("hidden");
      els.timeScrubber.min = "0";
      els.timeScrubber.max = String(Math.max(0, nStimuli - 1));
      els.timeScrubber.step = "1";
      syncPlaybackUI();

      if (has3D) {
        setViewMode(state.viewMode === "2d" ? "split" : state.viewMode);
        const ctrl = ensureScene3D();
        ctrl.setFibersVisible(state.showFibers);
        ctrl.setHighlightSprouts(state.highlightSprouts);
        ctrl.loadScene(manifest.scene3d, {
          axonPaths: axonPathsArr,
          unitType: unitTypeArr,
          spikeUnit: null,
          spikeSample: null,
          nmjSample: null,
          axonDelayMs: null,
          fsHz: manifest.fs_hz || 10000,
          nSamples: nWaveSamples,
          fiberGeom: fiberGeomArr,
          fiberMu: fiberMuArr,
          fiberReinnervated: fiberReinnArr,
          electrodePos: electrodePosArr,
          v2ElectrodePos: v2ElectrodePosArr,
          emgMono: null,
        });
        ctrl.setRetestVisitMode(state.retestMode);
        updateRetestHudSub();
        const stats = ctrl.updateStimulus(
          state.stimIdx,
          firedMask,
          nUnits,
          negPeakMV[state.stimIdx],
          maxNegPeakMV
        );
        updateHudText(stats);
        ctrl.resize();
      } else {
        setViewMode("2d");
      }

      hideEmptyState();
      updateHeader();
      buildChannelToggles();
      resizeCanvas();
      return;
    }

    state.isCmapScan = false;
    state.hasRetest = false;
    state.cmap = null;
    state.cmapScanBox = null;
    if (els.stimStepGroup) els.stimStepGroup.classList.add("hidden");

    const timeEntry = manifest.arrays?.time;
    const sigEntry = manifest.arrays?.signals;
    if (!timeEntry || !sigEntry) {
      showEmptyState("Manifest is missing 'time' or 'signals' binary arrays.");
      return;
    }

    const hasRaster = Boolean(
      manifest.raster && manifest.arrays?.spike_unit && manifest.arrays?.spike_sample
    );
    const has3D = Boolean(
      manifest.scene3d &&
        manifest.arrays?.axon_paths &&
        manifest.arrays?.axon_delay_ms &&
        manifest.arrays?.spike_unit &&
        manifest.arrays?.spike_sample
    );
    const unitTypeEntry = manifest.arrays?.unit_type;
    const nmjEntry = manifest.arrays?.nmj_sample;
    const hasFibers = Boolean(
      has3D && manifest.arrays?.fiber_geom && manifest.arrays?.fiber_mu
    );
    const hasElectrodes = Boolean(
      has3D && manifest.arrays?.electrode_pos && manifest.arrays?.emg_mono
    );

    const [
      timeArr,
      sigArr,
      spikeUnitArr,
      spikeSampleArr,
      unitTypeArr,
      nmjArr,
      axonPathsArr,
      axonDelayArr,
      fiberGeomArr,
      fiberMuArr,
      electrodePosArr,
      emgMonoArr,
    ] = await Promise.all([
      fetchBinaryArray(timeEntry),
      fetchBinaryArray(sigEntry),
      hasRaster || has3D ? fetchBinaryArray(manifest.arrays.spike_unit) : Promise.resolve(null),
      hasRaster || has3D ? fetchBinaryArray(manifest.arrays.spike_sample) : Promise.resolve(null),
      (hasRaster || has3D) && unitTypeEntry ? fetchBinaryArray(unitTypeEntry) : Promise.resolve(null),
      has3D && nmjEntry ? fetchBinaryArray(nmjEntry) : Promise.resolve(null),
      has3D ? fetchBinaryArray(manifest.arrays.axon_paths) : Promise.resolve(null),
      has3D ? fetchBinaryArray(manifest.arrays.axon_delay_ms) : Promise.resolve(null),
      hasFibers ? fetchBinaryArray(manifest.arrays.fiber_geom) : Promise.resolve(null),
      hasFibers ? fetchBinaryArray(manifest.arrays.fiber_mu) : Promise.resolve(null),
      hasElectrodes ? fetchBinaryArray(manifest.arrays.electrode_pos) : Promise.resolve(null),
      hasElectrodes ? fetchBinaryArray(manifest.arrays.emg_mono) : Promise.resolve(null),
    ]);

    const shape = sigEntry.shape || [1, timeArr.length];
    const nChannels = shape.length === 2 ? shape[0] : 1;
    const nSamples = shape.length === 2 ? shape[1] : shape[0];

    state.manifest = manifest;
    state.time = timeArr;
    state.signals = sigArr;
    state.nChannels = nChannels;
    state.nSamples = nSamples;
    state.visible = Array(nChannels).fill(true);
    state.raster = hasRaster ? manifest.raster : null;
    state.spikeUnit = spikeUnitArr;
    state.spikeSample = spikeSampleArr;
    state.nmjSample = nmjArr;
    state.unitType = unitTypeArr;
    state.showRaster = true;
    state.has3D = has3D;
    state.hasFibers = hasFibers;
    state.showFibers = true;
    state.tMin = nSamples > 0 ? timeArr[0] : 0;
    state.tMax = nSamples > 1 ? timeArr[nSamples - 1] : 1;
    state.viewStart = state.tMin;
    state.viewEnd = state.tMax;
    state.hoverX = null;
    state.hoverY = null;

    els.viewModeGroup.classList.toggle("hidden", !has3D);
    els.playbackBar.classList.toggle("hidden", !has3D);

    if (has3D) {
      // Pick an active initial playTime right after recruitment begins so pulses are visible immediately.
      let initialT = state.tMin + 0.28 * (state.tMax - state.tMin);
      if (spikeSampleArr && spikeSampleArr.length > 0) {
        let minSample = spikeSampleArr[0];
        for (let k = 1; k < spikeSampleArr.length; k++) {
          if (spikeSampleArr[k] < minSample) minSample = spikeSampleArr[k];
        }
        initialT = Math.min(state.tMax, minSample / (manifest.fs_hz || 10000) + 0.08);
      }
      state.playTime = initialT;
      els.timeScrubber.min = state.tMin;
      els.timeScrubber.max = state.tMax;
      els.timeScrubber.step = 1 / (manifest.fs_hz || 10000);
      syncPlaybackUI();

      setViewMode(state.viewMode === "2d" ? "split" : state.viewMode);
      const ctrl = ensureScene3D();
      ctrl.setFibersVisible(state.showFibers);
      ctrl.loadScene(manifest.scene3d, {
        axonPaths: axonPathsArr,
        unitType: unitTypeArr,
        spikeUnit: spikeUnitArr,
        spikeSample: spikeSampleArr,
        nmjSample: nmjArr,
        axonDelayMs: axonDelayArr,
        fsHz: manifest.fs_hz || 10000,
        nSamples,
        fiberGeom: fiberGeomArr,
        fiberMu: fiberMuArr,
        electrodePos: electrodePosArr,
        emgMono: emgMonoArr,
      });
      if (els.hudSub) {
        els.hudSub.textContent = hasElectrodes
          ? "Spinal root → Nerve → Muscle fibers → 8 Surface EMG electrodes (+orange / −cyan)"
          : "Spinal root (left) → Fascicular trunk → Muscle & IZ (right)";
      }
      const stats = ctrl.updateTime(state.playTime);
      updateHudText(stats);
      ctrl.resize();
    } else {
      setViewMode("2d");
    }

    hideEmptyState();
    updateHeader();
    buildChannelToggles();
    resizeCanvas();
  } catch (err) {
    showEmptyState(`Could not load run: ${err.message}`);
  }
}

function resizeCanvas() {
  const rect = els.canvas.parentElement.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;
  const dpr = window.devicePixelRatio || 1;
  els.canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  els.canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}

function lowerBound(arr, target) {
  let lo = 0;
  let hi = arr.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function formatTime(tSec) {
  const span = state.viewEnd - state.viewStart;
  if (span < 0.25) {
    return `${(tSec * 1000).toFixed(2)} ms`;
  }
  return `${tSec.toFixed(4)} s`;
}

function drawRaster(padLeft, plotW, yTop, height, tSpan) {
  const nUnits = Math.max(1, state.raster.n_units || 1);
  const types = state.raster.types || [
    { id: 0, label: "Type S", color: "#38bdf8" },
    { id: 1, label: "Type FR", color: "#34d399" },
    { id: 2, label: "Type FF", color: "#f472b6" },
  ];
  const colorByType = new Map(types.map((t) => [t.id, t.color]));
  const innerPadY = 22;
  const innerBottomY = 6;
  const innerH = Math.max(8, height - innerPadY - innerBottomY);
  const unitToY = (u) => {
    if (nUnits === 1) return yTop + innerPadY + innerH * 0.5;
    return yTop + innerPadY + ((nUnits - 1 - u) / (nUnits - 1)) * innerH;
  };

  ctx.fillStyle = "rgba(30, 41, 59, 0.35)";
  ctx.fillRect(padLeft, yTop, plotW, height);

  if (state.unitType && state.unitType.length === nUnits) {
    ctx.strokeStyle = "rgba(148, 163, 184, 0.16)";
    ctx.lineWidth = 1;
    for (let u = 1; u < nUnits; u++) {
      if (state.unitType[u] !== state.unitType[u - 1]) {
        const yDiv = 0.5 * (unitToY(u) + unitToY(u - 1));
        ctx.beginPath();
        ctx.moveTo(padLeft, yDiv);
        ctx.lineTo(padLeft + plotW, yDiv);
        ctx.stroke();
      }
    }
  }

  ctx.fillStyle = "#e2e8f0";
  ctx.font = "600 11px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText(state.raster.title || "Motor Unit Pool Spike Raster", padLeft + 8, yTop + 5);

  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "top";
  ctx.fillText(`MU ${nUnits}`, padLeft - 8, yTop + innerPadY - 4);
  ctx.textBaseline = "bottom";
  ctx.fillText("MU 1", padLeft - 8, yTop + height - 4);
  ctx.textBaseline = "middle";
  ctx.fillText("MU", padLeft - 8, yTop + height * 0.5);

  ctx.font = "600 11px system-ui, sans-serif";
  ctx.textBaseline = "top";
  let rx = padLeft + plotW - 10;
  for (let i = types.length - 1; i >= 0; i--) {
    const tInfo = types[i];
    const textW = ctx.measureText(tInfo.label).width;
    ctx.textAlign = "right";
    ctx.fillStyle = "#cbd5e1";
    ctx.fillText(tInfo.label, rx, yTop + 5);
    rx -= textW + 5;
    ctx.fillStyle = tInfo.color;
    ctx.fillRect(rx - 8, yTop + 7, 8, 8);
    rx -= 18;
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(padLeft, yTop + innerPadY - 2, plotW, innerH + 4);
  ctx.clip();

  const tickHalfH = Math.max(1.5, Math.min(4.0, (innerH / nUnits) * 0.48));
  const paths = new Map();
  for (const tInfo of types) {
    paths.set(tInfo.id, []);
  }

  const totalSpikes = state.spikeUnit.length;
  for (let k = 0; k < totalSpikes; k++) {
    const sIdx = state.spikeSample[k];
    const tSec = state.time[sIdx];
    if (tSec < state.viewStart || tSec > state.viewEnd) continue;
    const u = state.spikeUnit[k];
    const tid = state.unitType && u < state.unitType.length ? state.unitType[u] : 0;
    const x = padLeft + ((tSec - state.viewStart) / tSpan) * plotW;
    const y = unitToY(u);
    let bucket = paths.get(tid);
    if (!bucket) {
      bucket = [];
      paths.set(tid, bucket);
    }
    bucket.push(x, y);
  }

  ctx.lineWidth = 1.4;
  for (const [tid, coords] of paths.entries()) {
    if (coords.length === 0) continue;
    ctx.strokeStyle = colorByType.get(tid) || "#e2e8f0";
    ctx.beginPath();
    for (let i = 0; i < coords.length; i += 2) {
      const x = coords[i];
      const y = coords[i + 1];
      ctx.moveTo(x, y - tickHalfH);
      ctx.lineTo(x, y + tickHalfH);
    }
    ctx.stroke();
  }
  ctx.restore();

  return { yTop, height, innerPadY, innerH, nUnits };
}

function drawCmapScan(width, height) {
  const cm = state.cmap;
  if (!cm) return;

  const pad = { left: 70, right: 22, top: 18, bottom: 32 };
  const plotW = Math.max(10, width - pad.left - pad.right);
  const availH = Math.max(80, height - pad.top - pad.bottom);
  const gap = 36;
  const scanH = Math.max(60, (availH - gap) * 0.54);
  const waveH = Math.max(60, availH - gap - scanH);
  const scanTop = pad.top;
  const waveTop = pad.top + scanH + gap;

  const hasV2 = Boolean(state.hasRetest && cm.v2);
  const showV1 = !hasV2 || state.retestMode !== "v2";
  const showV2 = hasV2 && state.retestMode !== "v1";
  const isV2Only = hasV2 && state.retestMode === "v2";
  const activeV = isV2Only ? cm.v2 : cm;

  // --- Top panel: CMAP Scan Curve (Stimulus mA vs CMAP Neg-Peak mV) ---
  let stimMin = Infinity;
  let stimMax = -Infinity;
  let yMaxScan = 0.5;
  if (showV1) {
    stimMin = Math.min(stimMin, cm.stimMA[0]);
    stimMax = Math.max(stimMax, cm.stimMA[cm.nStimuli - 1]);
    yMaxScan = Math.max(yMaxScan, cm.maxPlotMV);
  }
  if (showV2) {
    stimMin = Math.min(stimMin, cm.v2.stimMA[0]);
    stimMax = Math.max(stimMax, cm.v2.stimMA[cm.v2.nStimuli - 1]);
    yMaxScan = Math.max(yMaxScan, cm.v2.maxPlotMV || cm.v2.maxNegPeakMV * 1.1);
  }
  if (!Number.isFinite(stimMin)) {
    stimMin = cm.stimMA[0];
    stimMax = cm.stimMA[cm.nStimuli - 1];
  }
  stimMax = Math.max(stimMin + 0.5, stimMax);
  const stimSpan = stimMax - stimMin;
  yMaxScan = Math.max(0.5, yMaxScan);

  state.cmapScanBox = {
    left: pad.left,
    right: pad.left + plotW,
    top: scanTop,
    bottom: scanTop + scanH,
    stimMin,
    stimMax,
  };

  const stimToX = (mA) => pad.left + ((mA - stimMin) / stimSpan) * plotW;
  const scanToY = (mV) => scanTop + 8 + ((yMaxScan - mV) / yMaxScan) * Math.max(10, scanH - 16);

  ctx.fillStyle = "rgba(30, 41, 59, 0.35)";
  ctx.fillRect(pad.left, scanTop, plotW, scanH);

  // Grid lines & X ticks (mA)
  const nXTicks = Math.max(4, Math.min(9, Math.floor(plotW / 100)));
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let i = 0; i <= nXTicks; i++) {
    const frac = i / nXTicks;
    const x = pad.left + frac * plotW;
    const mA = stimMin + frac * stimSpan;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, scanTop);
    ctx.lineTo(x, scanTop + scanH);
    ctx.stroke();
    ctx.fillStyle = "#94a3b8";
    ctx.fillText(`${mA.toFixed(1)} mA`, x, scanTop + scanH + 6);
  }

  // Y-axis labels for Scan
  ctx.textAlign = "right";
  ctx.fillStyle = "#94a3b8";
  ctx.textBaseline = "top";
  ctx.fillText(yMaxScan.toFixed(1), pad.left - 8, scanTop + 4);
  ctx.textBaseline = "bottom";
  ctx.fillText("0.0", pad.left - 8, scanTop + scanH - 4);
  ctx.textBaseline = "middle";
  ctx.fillText("mV", pad.left - 8, scanTop + scanH * 0.5);

  // Dashed amber reference curve for Scalar Sum (active visit, no phase cancellation)
  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.left, scanTop, plotW, scanH);
  ctx.clip();

  const scalarArr = activeV.scalarSumMV;
  if (scalarArr && scalarArr.length === activeV.nStimuli) {
    ctx.strokeStyle = "rgba(251, 191, 36, 0.65)";
    ctx.lineWidth = 1.4;
    ctx.setLineDash([5, 4]);
    ctx.beginPath();
    for (let i = 0; i < activeV.nStimuli; i++) {
      const x = stimToX(activeV.stimMA[i]);
      const y = scanToY(scalarArr[i]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Cyan scatter dots for true phase-cancelled CMAP Neg-Peak (Visit 1)
  if (showV1) {
    ctx.fillStyle = "rgba(56, 189, 248, 0.78)";
    for (let i = 0; i < cm.nStimuli; i++) {
      const x = stimToX(cm.stimMA[i]);
      const y = scanToY(cm.negPeakMV[i]);
      ctx.fillRect(x - 1.5, y - 1.5, 3, 3);
    }
  }

  // Pink scatter dots for physical Visit-2 retest
  if (showV2) {
    ctx.fillStyle = "rgba(244, 114, 182, 0.82)";
    for (let i = 0; i < cm.v2.nStimuli; i++) {
      const x = stimToX(cm.v2.stimMA[i]);
      const y = scanToY(cm.v2.negPeakMV[i]);
      ctx.fillRect(x - 1.5, y - 1.5, 3, 3);
    }
  }

  // Active stimulus highlight ring + guide line
  const curS = Math.min(activeV.nStimuli - 1, Math.max(0, state.stimIdx));
  const curX = stimToX(activeV.stimMA[curS]);
  const curY = scanToY(activeV.negPeakMV[curS]);
  ctx.strokeStyle = "rgba(251, 191, 36, 0.85)";
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(curX, scanTop);
  ctx.lineTo(curX, scanTop + scanH);
  ctx.stroke();

  ctx.fillStyle = "#fbbf24";
  ctx.beginPath();
  ctx.arc(curX, curY, 4.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  // Top panel title + legend
  ctx.fillStyle = "#e2e8f0";
  ctx.font = "600 11px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  const visitTitle = isV2Only ? "Visit 2" : showV1 && showV2 ? "Visit 1 + Visit 2" : "Visit 1";
  ctx.fillText(`CMAP Scan (${cm.meta.muscle} · ${visitTitle} · Click/Drag to scrub)`, pad.left + 8, scanTop + 6);

  ctx.textAlign = "right";
  if (showV1 && showV2) {
    ctx.fillStyle = "#fbbf24";
    ctx.fillText("--- V1 Scalar", pad.left + plotW - 10, scanTop + 6);
    ctx.fillStyle = "#f472b6";
    ctx.fillText("● Visit 2", pad.left + plotW - 105, scanTop + 6);
    ctx.fillStyle = "#38bdf8";
    ctx.fillText("● Visit 1", pad.left + plotW - 175, scanTop + 6);
  } else if (isV2Only) {
    ctx.fillStyle = "#fbbf24";
    ctx.fillText("--- V2 Scalar sum", pad.left + plotW - 10, scanTop + 6);
    ctx.fillStyle = "#f472b6";
    ctx.fillText("● Visit 2 CMAP Neg-Peak", pad.left + plotW - 135, scanTop + 6);
  } else {
    ctx.fillStyle = "#fbbf24";
    ctx.fillText("--- Scalar sum (no cancel)", pad.left + plotW - 10, scanTop + 6);
    ctx.fillStyle = "#38bdf8";
    ctx.fillText("● Visit 1 CMAP Neg-Peak", pad.left + plotW - 175, scanTop + 6);
  }

  // --- Bottom panel: Evoked 10 kHz Belly-Tendon CMAP Waveform ---
  const activeTimeMs = activeV.timeMs && activeV.nWaveSamples > 0 ? activeV.timeMs : cm.timeMs;
  const activeWavesMV = activeV.waveformsMV && activeV.nWaveSamples > 0 ? activeV.waveformsMV : cm.waveformsMV;
  const activeNWave = activeV.nWaveSamples > 0 ? activeV.nWaveSamples : cm.nWaveSamples;
  const tMinW = activeTimeMs[0];
  const tMaxW = Math.max(tMinW + 1, activeTimeMs[activeNWave - 1]);
  const tSpanW = tMaxW - tMinW;
  const activeOff = curS * activeNWave;
  const sign = state.cmapNegUp ? -1.0 : 1.0;
  const artifactEndMs = cm.meta.artifact_end_ms ?? 2.2;

  const baseWaveMin = showV1 && showV2
    ? Math.min(cm.waveMinMV, cm.v2.waveMinMV ?? cm.waveMinMV)
    : (activeV.waveMinMV ?? cm.waveMinMV);
  const baseWaveMax = showV1 && showV2
    ? Math.max(cm.waveMaxMV, cm.v2.waveMaxMV ?? cm.waveMaxMV)
    : (activeV.waveMaxMV ?? cm.waveMaxMV);
  let yMinW = state.cmapNegUp ? -baseWaveMax : baseWaveMin;
  let yMaxW = state.cmapNegUp ? -baseWaveMin : baseWaveMax;
  if (state.cmapAutoScale) {
    let vMin = Infinity;
    let vMax = -Infinity;
    for (let i = 0; i < activeNWave; i++) {
      const tm = activeTimeMs[i];
      if (tm >= -0.3 && tm < artifactEndMs) continue;
      const v = activeWavesMV[activeOff + i] * sign;
      if (v < vMin) vMin = v;
      if (v > vMax) vMax = v;
    }
    if (!Number.isFinite(vMin) || !Number.isFinite(vMax)) {
      vMin = -0.05;
      vMax = 0.05;
    }
    const padVal = Math.max(0.015, (vMax - vMin) * 0.14);
    yMinW = Math.min(-0.01, vMin - padVal);
    yMaxW = Math.max(0.01, vMax + padVal);
  }
  const ySpanW = Math.max(0.02, yMaxW - yMinW);

  const msToX = (ms) => pad.left + ((ms - tMinW) / tSpanW) * plotW;
  const waveToY = (mV) => waveTop + 8 + ((yMaxW - mV) / ySpanW) * Math.max(10, waveH - 16);

  ctx.fillStyle = "rgba(30, 41, 59, 0.35)";
  ctx.fillRect(pad.left, waveTop, plotW, waveH);

  // X ticks (ms)
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (let i = 0; i <= nXTicks; i++) {
    const frac = i / nXTicks;
    const x = pad.left + frac * plotW;
    const msVal = tMinW + frac * tSpanW;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, waveTop);
    ctx.lineTo(x, waveTop + waveH);
    ctx.stroke();
    ctx.fillStyle = "#94a3b8";
    ctx.fillText(`${msVal.toFixed(1)} ms`, x, waveTop + waveH + 6);
  }

  // Stimulus onset marker at t = 0.0 ms
  if (tMinW < 0 && tMaxW > 0) {
    const xStim = msToX(0);
    ctx.strokeStyle = "rgba(251, 191, 36, 0.45)";
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(xStim, waveTop);
    ctx.lineTo(xStim, waveTop + waveH);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "rgba(251, 191, 36, 0.85)";
    ctx.font = "600 10px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "bottom";
    ctx.fillText("Stim", xStim + 4, waveTop + waveH - 4);
  }

  // Zero baseline
  if (yMinW < 0 && yMaxW > 0) {
    const yZero = waveToY(0);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(pad.left, yZero);
    ctx.lineTo(pad.left + plotW, yZero);
    ctx.stroke();
  }

  // Y labels (automatically switch to uV below 1.0 mV peak)
  const useUV = state.cmapAutoScale && Math.max(Math.abs(yMinW), Math.abs(yMaxW)) < 1.0;
  const yUnit = useUV ? "µV" : "mV";
  const formatWaveY = (valMV) => {
    if (useUV) {
      const uv = valMV * 1000.0;
      return Math.abs(uv) < 100 ? uv.toFixed(1) : uv.toFixed(0);
    }
    return Math.abs(ySpanW) < 5.0 ? valMV.toFixed(2) : valMV.toFixed(1);
  };

  ctx.textAlign = "right";
  ctx.fillStyle = "#94a3b8";
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
  ctx.textBaseline = "top";
  ctx.fillText(formatWaveY(yMaxW), pad.left - 8, waveTop + 4);
  ctx.textBaseline = "bottom";
  ctx.fillText(formatWaveY(yMinW), pad.left - 8, waveTop + waveH - 4);
  ctx.textBaseline = "middle";
  ctx.fillText(yUnit, pad.left - 8, waveTop + waveH * 0.5);

  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.left, waveTop, plotW, waveH);
  ctx.clip();

  // Ghost family (~24 evenly spaced traces) in fixed global-scale mode
  if (!state.cmapAutoScale) {
    const ghostStep = Math.max(1, Math.floor(activeV.nStimuli / 24));
    ctx.strokeStyle = isV2Only ? "rgba(244, 114, 182, 0.14)" : "rgba(56, 189, 248, 0.14)";
    ctx.lineWidth = 1;
    for (let s = 0; s < activeV.nStimuli; s += ghostStep) {
      const rowOff = s * activeNWave;
      ctx.beginPath();
      for (let i = 0; i < activeNWave; i++) {
        const x = msToX(activeTimeMs[i]);
        const y = waveToY(activeWavesMV[rowOff + i] * sign);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }
  }

  // Visit-2 overlay waveform (only in Both mode) drawn behind Visit-1
  if (showV1 && showV2 && cm.v2.waveformsMV && cm.v2.timeMs && cm.v2.nWaveSamples > 0) {
    const v2S = Math.min(
      cm.v2.nStimuli - 1,
      Math.round((curS / Math.max(1, cm.nStimuli - 1)) * (cm.v2.nStimuli - 1))
    );
    const v2Off = v2S * cm.v2.nWaveSamples;
    ctx.strokeStyle = "rgba(244, 114, 182, 0.72)";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    for (let i = 0; i < cm.v2.nWaveSamples; i++) {
      const x = msToX(cm.v2.timeMs[i]);
      const y = waveToY(cm.v2.waveformsMV[v2Off + i] * sign);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
  }

  // Active stimulus full 10 kHz waveform + post-artifact negative peak marker
  let bestNegPeakRaw = Infinity;
  let peakIdx = -1;
  ctx.strokeStyle = isV2Only ? "#f472b6" : "#38bdf8";
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  for (let i = 0; i < activeNWave; i++) {
    const rawV = activeWavesMV[activeOff + i];
    if (activeTimeMs[i] >= artifactEndMs && rawV < bestNegPeakRaw) {
      bestNegPeakRaw = rawV;
      peakIdx = i;
    }
    const x = msToX(activeTimeMs[i]);
    const y = waveToY(rawV * sign);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();

  if (peakIdx >= 0 && bestNegPeakRaw < 0) {
    ctx.fillStyle = "#f43f5e";
    ctx.beginPath();
    ctx.arc(msToX(activeTimeMs[peakIdx]), waveToY(bestNegPeakRaw * sign), 4.0, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.restore();

  // Count active MUs for current stimulus & compute phase cancellation
  let activeMus = 0;
  const activeMask = activeV.firedMask || cm.firedMask;
  const fmOff = curS * cm.nUnits;
  for (let u = 0; u < cm.nUnits; u++) {
    if (activeMask[fmOff + u] > 0) activeMus += 1;
  }
  const scSum = activeV.scalarSumMV ? activeV.scalarSumMV[curS] : 0;
  const p2pVal = activeV.p2pMV ? activeV.p2pMV[curS] : 0;
  const cancelPct = scSum > 0.05 ? Math.max(0, (1 - activeV.negPeakMV[curS] / scSum) * 100) : 0;

  ctx.fillStyle = "#e2e8f0";
  ctx.font = "600 11px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  const vPrefix = isV2Only ? "[V2] " : showV1 && showV2 ? "[V1+V2] " : "[V1] ";
  ctx.fillText(
    `${vPrefix}Evoked 10 kHz CMAP (G1−G2) — Stim #${curS + 1} (${activeV.stimMA[curS].toFixed(2)} mA) · Active MUs: ${activeMus}/${cm.nUnits}`,
    pad.left + 8,
    waveTop + 6
  );
  ctx.textAlign = "right";
  ctx.fillStyle = "#94a3b8";
  ctx.fillText(
    `Neg-Peak: ${activeV.negPeakMV[curS].toFixed(2)} mV | P2P: ${p2pVal.toFixed(2)} mV | Cancel: ${cancelPct.toFixed(1)}%`,
    pad.left + plotW - 10,
    waveTop + 6
  );

  // Statusbar readout (overridden by crosshair hover below when pointer is inside a plot)
  els.cursorTime.textContent = `${vPrefix}Stim #${curS + 1} (${activeV.stimMA[curS].toFixed(2)} mA)`;
  els.cursorValues.textContent =
    `Active MUs: ${activeMus}/${cm.nUnits}   |   Neg-Peak: ${activeV.negPeakMV[curS].toFixed(2)} mV   |   ` +
    `Scalar Sum: ${scSum.toFixed(2)} mV   |   Phase Cancel: ${cancelPct.toFixed(1)}%`;

  // --- Interactive crosshairs + exact X/Y axis tags on BOTH plots ---
  const hx = state.hoverX;
  const hy = state.hoverY;
  const drawAxisTag = (text, cx, cy, align = "center") => {
    ctx.font = "600 10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
    const tw = ctx.measureText(text).width;
    const bw = tw + 10;
    const bh = 16;
    let bx = cx - bw * 0.5;
    if (align === "right") bx = cx - bw;
    else if (align === "left") bx = cx;
    const by = cy - bh * 0.5;
    ctx.fillStyle = "rgba(15, 23, 42, 0.94)";
    ctx.strokeStyle = "rgba(56, 189, 248, 0.85)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.roundRect(bx, by, bw, bh, 4);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#f8fafc";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, bx + bw * 0.5, by + bh * 0.5 + 0.5);
  };

  if (hx !== null && hy !== null && hx >= pad.left && hx <= pad.left + plotW) {
    // 1. Hover inside Top CMAP Scan plot
    if (hy >= scanTop && hy <= scanTop + scanH) {
      const hoverMA = stimMin + ((hx - pad.left) / plotW) * stimSpan;
      const hoverMV = yMaxScan - ((hy - (scanTop + 8)) / Math.max(10, scanH - 16)) * yMaxScan;

      ctx.save();
      ctx.strokeStyle = "rgba(226, 232, 240, 0.55)";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(hx, scanTop);
      ctx.lineTo(hx, scanTop + scanH);
      ctx.moveTo(pad.left, hy);
      ctx.lineTo(pad.left + plotW, hy);
      ctx.stroke();
      ctx.setLineDash([]);

      // Nearest point on active visit
      let nearI = 0;
      let nearD = Infinity;
      for (let i = 0; i < activeV.nStimuli; i++) {
        const d = Math.abs(activeV.stimMA[i] - hoverMA);
        if (d < nearD) { nearD = d; nearI = i; }
      }
      const nx = stimToX(activeV.stimMA[nearI]);
      const ny = scanToY(activeV.negPeakMV[nearI]);
      ctx.strokeStyle = "#f8fafc";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(nx, ny, 4.5, 0, Math.PI * 2);
      ctx.stroke();

      drawAxisTag(`${hoverMA.toFixed(2)} mA`, Math.min(pad.left + plotW - 34, Math.max(pad.left + 34, hx)), scanTop + scanH + 12);
      drawAxisTag(`${hoverMV.toFixed(2)} mV`, pad.left - 4, Math.min(scanTop + scanH - 8, Math.max(scanTop + 8, hy)), "right");
      ctx.restore();

      els.cursorTime.textContent = `Scan Cursor: ${hoverMA.toFixed(2)} mA, ${hoverMV.toFixed(3)} mV`;
      els.cursorValues.textContent =
        `Nearest ${isV2Only ? "V2" : "V1"} [#${nearI + 1}]: ${activeV.stimMA[nearI].toFixed(2)} mA → ` +
        `${activeV.negPeakMV[nearI].toFixed(3)} mV` +
        `   |   Active Stim #${curS + 1}: ${activeMus}/${cm.nUnits} MUs`;
    }
    // 2. Hover inside Bottom 10 kHz Waveform plot
    else if (hy >= waveTop && hy <= waveTop + waveH) {
      const hoverMs = tMinW + ((hx - pad.left) / plotW) * tSpanW;
      const hoverYVal = yMaxW - ((hy - (waveTop + 8)) / Math.max(10, waveH - 16)) * ySpanW;

      ctx.save();
      ctx.strokeStyle = "rgba(226, 232, 240, 0.55)";
      ctx.lineWidth = 1;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(hx, waveTop);
      ctx.lineTo(hx, waveTop + waveH);
      ctx.moveTo(pad.left, hy);
      ctx.lineTo(pad.left + plotW, hy);
      ctx.stroke();
      ctx.setLineDash([]);

      // Nearest waveform sample on active trace
      const dtMs = activeNWave > 1 ? (tMaxW - tMinW) / (activeNWave - 1) : 0.1;
      const sampI = Math.min(activeNWave - 1, Math.max(0, Math.round((hoverMs - tMinW) / Math.max(1e-6, dtMs))));
      const sampMs = activeTimeMs[sampI];
      const sampDispMV = activeWavesMV[activeOff + sampI] * sign;
      const sx = msToX(sampMs);
      const sy = waveToY(sampDispMV);
      ctx.fillStyle = "#f8fafc";
      ctx.beginPath();
      ctx.arc(sx, sy, 3.5, 0, Math.PI * 2);
      ctx.fill();

      const yTagStr = useUV ? `${(hoverYVal * 1000).toFixed(1)} µV` : `${hoverYVal.toFixed(2)} mV`;
      const sDispStr = useUV ? `${(sampDispMV * 1000).toFixed(1)} µV` : `${sampDispMV.toFixed(3)} mV`;
      drawAxisTag(`${hoverMs.toFixed(2)} ms`, Math.min(pad.left + plotW - 34, Math.max(pad.left + 34, hx)), waveTop + waveH + 12);
      drawAxisTag(yTagStr, pad.left - 4, Math.min(waveTop + waveH - 8, Math.max(waveTop + 8, hy)), "right");
      ctx.restore();

      els.cursorTime.textContent = `Wave Cursor: ${hoverMs.toFixed(2)} ms, ${yTagStr}`;
      els.cursorValues.textContent =
        `${isV2Only ? "V2" : "V1"} Trace @ ${sampMs.toFixed(2)} ms: ${sDispStr} (${state.cmapNegUp ? "Neg-Up" : "Raw"})` +
        `   |   Stim #${curS + 1}: ${activeV.stimMA[curS].toFixed(2)} mA · ${activeMus}/${cm.nUnits} MUs`;
    }
  }
}

function draw() {
  const rect = els.canvas.parentElement.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;
  const width = rect.width;
  const height = rect.height;

  ctx.clearRect(0, 0, width, height);
  if (state.isCmapScan && state.cmap) {
    drawCmapScan(width, height);
    return;
  }
  if (!state.time || !state.signals || state.nSamples === 0) return;

  const pad = { left: 74, right: 20, top: 18, bottom: 34 };
  const plotW = Math.max(10, width - pad.left - pad.right);
  const plotH = Math.max(10, height - pad.top - pad.bottom);

  const activeChannels = [];
  for (let ch = 0; ch < state.nChannels; ch++) {
    if (state.visible[ch]) activeChannels.push(ch);
  }
  const rasterVisible = Boolean(state.raster && state.showRaster && state.spikeUnit && state.spikeSample);

  const tSpan = Math.max(1e-6, state.viewEnd - state.viewStart);
  const nTicks = Math.max(4, Math.min(10, Math.floor(plotW / 110)));

  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";

  for (let i = 0; i <= nTicks; i++) {
    const frac = i / nTicks;
    const x = pad.left + frac * plotW;
    const tVal = state.viewStart + frac * tSpan;

    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, pad.top);
    ctx.lineTo(x, pad.top + plotH);
    ctx.stroke();

    ctx.fillStyle = "#94a3b8";
    ctx.fillText(formatTime(tVal), x, pad.top + plotH + 8);
  }

  if (!rasterVisible && activeChannels.length === 0) {
    ctx.fillStyle = "#94a3b8";
    ctx.font = "14px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("No panels selected.", pad.left + plotW / 2, pad.top + plotH / 2);
    return;
  }

  let rasterLayout = null;
  let signalsTop = pad.top;
  let signalsH = plotH;

  if (rasterVisible) {
    const panelGap = activeChannels.length > 0 ? 14 : 0;
    const rasterH = activeChannels.length > 0 ? Math.max(90, plotH * 0.42) : plotH;
    rasterLayout = drawRaster(pad.left, plotW, pad.top, rasterH, tSpan);
    signalsTop = pad.top + rasterH + panelGap;
    signalsH = Math.max(10, plotH - rasterH - panelGap);
  }

  const iStart = Math.max(0, lowerBound(state.time, state.viewStart) - 1);
  const iEnd = Math.min(state.nSamples - 1, lowerBound(state.time, state.viewEnd) + 1);
  const rowGap = 10;
  const rowH =
    activeChannels.length > 0
      ? (signalsH - rowGap * (activeChannels.length - 1)) / activeChannels.length
      : 0;
  const channelsMeta = state.manifest.channels || [];

  activeChannels.forEach((ch, rowIdx) => {
    const yTop = signalsTop + rowIdx * (rowH + rowGap);
    const yMid = yTop + rowH / 2;
    const meta = channelsMeta[ch] || {};
    const color = meta.color || DEFAULT_COLORS[ch % DEFAULT_COLORS.length];
    const unit = meta.unit || "";
    const name = meta.name || `Ch ${ch + 1}`;
    const rowOffset = ch * state.nSamples;

    let yMin;
    let yMax;
    if (Array.isArray(meta.ylim) && meta.ylim.length === 2 && meta.ylim[1] > meta.ylim[0]) {
      yMin = meta.ylim[0];
      yMax = meta.ylim[1];
    } else {
      let vMin = Infinity;
      let vMax = -Infinity;
      for (let i = iStart; i <= iEnd; i++) {
        const v = state.signals[rowOffset + i];
        if (v < vMin) vMin = v;
        if (v > vMax) vMax = v;
      }
      if (!Number.isFinite(vMin) || !Number.isFinite(vMax)) {
        yMin = -1;
        yMax = 1;
      } else if (vMax - vMin < 1e-6) {
        const center = 0.5 * (vMin + vMax);
        yMin = center - 1;
        yMax = center + 1;
      } else {
        const padVal = (vMax - vMin) * 0.1;
        yMin = vMin - padVal;
        yMax = vMax + padVal;
      }
    }

    const innerPadY = 6;
    const innerH = Math.max(4, rowH - innerPadY * 2);
    const ySpan = yMax - yMin;
    const valToY = (v) => yTop + innerPadY + ((yMax - v) / ySpan) * innerH;

    ctx.fillStyle = "rgba(30, 41, 59, 0.35)";
    ctx.fillRect(pad.left, yTop, plotW, rowH);

    if (yMin < 0 && yMax > 0) {
      const yZero = valToY(0);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad.left, yZero);
      ctx.lineTo(pad.left + plotW, yZero);
      ctx.stroke();
    }

    ctx.fillStyle = color;
    ctx.font = "600 11px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(name, pad.left + 8, yTop + 6);

    const decimals = ySpan < 10 ? 2 : 1;
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
    ctx.textAlign = "right";
    ctx.textBaseline = "top";
    ctx.fillText(yMax.toFixed(decimals), pad.left - 8, yTop + 4);
    ctx.textBaseline = "bottom";
    ctx.fillText(yMin.toFixed(decimals), pad.left - 8, yTop + rowH - 4);
    if (unit) {
      ctx.textBaseline = "middle";
      ctx.fillText(unit, pad.left - 8, yMid);
    }

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.left, yTop, plotW, rowH);
    ctx.clip();

    ctx.strokeStyle = color;
    ctx.lineWidth = 1.6;
    ctx.beginPath();

    const visibleCount = iEnd - iStart + 1;
    if (visibleCount > plotW * 2) {
      const pxCount = Math.floor(plotW);
      for (let px = 0; px < pxCount; px++) {
        const t0 = state.viewStart + (px / pxCount) * tSpan;
        const t1 = state.viewStart + ((px + 1) / pxCount) * tSpan;
        const b0 = Math.max(iStart, lowerBound(state.time, t0));
        const b1 = Math.min(iEnd, lowerBound(state.time, t1));
        let vMin = Infinity;
        let vMax = -Infinity;
        for (let i = b0; i <= b1; i++) {
          const val = state.signals[rowOffset + i];
          if (val < vMin) vMin = val;
          if (val > vMax) vMax = val;
        }
        if (vMin === Infinity) continue;
        const x = pad.left + px;
        ctx.moveTo(x, valToY(vMax));
        ctx.lineTo(x, valToY(vMin));
      }
    } else {
      for (let i = iStart; i <= iEnd; i++) {
        const x = pad.left + ((state.time[i] - state.viewStart) / tSpan) * plotW;
        const y = valToY(state.signals[rowOffset + i]);
        if (i === iStart) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
    ctx.restore();
  });

  // Synchronized 3D playback playhead line.
  if (state.has3D && state.playTime >= state.viewStart && state.playTime <= state.viewEnd) {
    const playX = pad.left + ((state.playTime - state.viewStart) / tSpan) * plotW;
    ctx.strokeStyle = "rgba(251, 191, 36, 0.9)";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(playX, pad.top);
    ctx.lineTo(playX, pad.top + plotH);
    ctx.stroke();
  }

  // Hover crosshair & status bar readout.
  if (state.hoverX !== null && state.hoverX >= pad.left && state.hoverX <= pad.left + plotW) {
    const frac = (state.hoverX - pad.left) / plotW;
    const tHover = state.viewStart + frac * tSpan;
    let idx = lowerBound(state.time, tHover);
    if (idx > 0 && Math.abs(state.time[idx - 1] - tHover) < Math.abs(state.time[idx] - tHover)) {
      idx -= 1;
    }

    const snapX = pad.left + ((state.time[idx] - state.viewStart) / tSpan) * plotW;
    ctx.strokeStyle = "rgba(226, 232, 240, 0.45)";
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(snapX, pad.top);
    ctx.lineTo(snapX, pad.top + plotH);
    ctx.stroke();
    ctx.setLineDash([]);

    els.cursorTime.textContent = `t = ${state.time[idx].toFixed(4)} s`;
    els.cursorValues.innerHTML = "";

    if (
      rasterLayout &&
      state.hoverY !== null &&
      state.hoverY >= rasterLayout.yTop &&
      state.hoverY <= rasterLayout.yTop + rasterLayout.height
    ) {
      const rel = Math.min(
        1,
        Math.max(0, (state.hoverY - (rasterLayout.yTop + rasterLayout.innerPadY)) / rasterLayout.innerH)
      );
      const hoveredMu = Math.round((1 - rel) * (rasterLayout.nUnits - 1)) + 1;
      const item = document.createElement("span");
      item.className = "cursor-val-item";
      const dot = document.createElement("span");
      dot.className = "swatch";
      dot.style.backgroundColor = "#e2e8f0";
      const txt = document.createElement("span");
      txt.textContent = `Raster: MU #${hoveredMu}`;
      item.append(dot, txt);
      els.cursorValues.appendChild(item);
    }

    activeChannels.forEach((ch) => {
      const meta = channelsMeta[ch] || {};
      const color = meta.color || DEFAULT_COLORS[ch % DEFAULT_COLORS.length];
      const name = meta.name || `Ch ${ch + 1}`;
      const unit = meta.unit ? ` ${meta.unit}` : "";
      const val = state.signals[ch * state.nSamples + idx];

      const item = document.createElement("span");
      item.className = "cursor-val-item";
      const dot = document.createElement("span");
      dot.className = "swatch";
      dot.style.backgroundColor = color;
      const txt = document.createElement("span");
      txt.textContent = `${name}: ${val.toFixed(4)}${unit}`;
      item.append(dot, txt);
      els.cursorValues.appendChild(item);
    });
  } else {
    els.cursorTime.textContent = "t = —";
    els.cursorValues.textContent = "Hover over the plot to inspect samples";
  }
}

els.canvas.addEventListener(
  "wheel",
  (e) => {
    if (!state.time) return;
    e.preventDefault();
    const rect = els.canvas.getBoundingClientRect();
    const padLeft = 74;
    const padRight = 20;
    const plotW = Math.max(10, rect.width - padLeft - padRight);
    const frac = Math.min(1, Math.max(0, (e.clientX - rect.left - padLeft) / plotW));

    const span = state.viewEnd - state.viewStart;
    const totalSpan = state.tMax - state.tMin;
    const zoomFactor = e.deltaY < 0 ? 0.8 : 1.25;
    const minSpan = Math.min(totalSpan, 5 / (state.manifest?.fs_hz || 1000));
    const newSpan = Math.max(minSpan, Math.min(totalSpan, span * zoomFactor));

    const anchorTime = state.viewStart + frac * span;
    let newStart = anchorTime - frac * newSpan;
    let newEnd = newStart + newSpan;

    if (newStart < state.tMin) {
      newStart = state.tMin;
      newEnd = state.tMin + newSpan;
    }
    if (newEnd > state.tMax) {
      newEnd = state.tMax;
      newStart = Math.max(state.tMin, state.tMax - newSpan);
    }

    state.viewStart = newStart;
    state.viewEnd = newEnd;
    draw();
  },
  { passive: false }
);

function selectStimFromClientX(clientX) {
  if (!state.isCmapScan || !state.cmap || !state.cmapScanBox) return;
  const v = getActiveCmapVisit();
  const rect = els.canvas.getBoundingClientRect();
  const x = clientX - rect.left;
  const box = state.cmapScanBox;
  const frac = Math.min(1, Math.max(0, (x - box.left) / Math.max(1, box.right - box.left)));
  const stimMin = box.stimMin ?? v.stimMA[0];
  const stimMax = box.stimMax ?? v.stimMA[v.nStimuli - 1];
  const targetMA = stimMin + frac * (stimMax - stimMin);
  let best = 0;
  let bestDist = Infinity;
  for (let i = 0; i < v.nStimuli; i++) {
    const d = Math.abs(v.stimMA[i] - targetMA);
    if (d < bestDist) {
      bestDist = d;
      best = i;
    }
  }
  state.stimIdx = best;
  state.stimFloat = best;
  syncPlaybackUI();
  draw();
}

function stepStimulus(delta) {
  if (!state.isCmapScan || !state.cmap) return;
  const v = getActiveCmapVisit();
  setPlaying(false);
  state.stimIdx = Math.min(v.nStimuli - 1, Math.max(0, state.stimIdx + delta));
  state.stimFloat = state.stimIdx;
  syncPlaybackUI();
  draw();
}

els.canvas.addEventListener("mousedown", (e) => {
  if (e.button !== 0) return;
  if (state.isCmapScan && state.cmap) {
    const rect = els.canvas.getBoundingClientRect();
    const ly = e.clientY - rect.top;
    if (!state.cmapScanBox || (ly >= state.cmapScanBox.top && ly <= state.cmapScanBox.bottom)) {
      state.isDragging = true;
      selectStimFromClientX(e.clientX);
    }
    return;
  }
  if (!state.time) return;
  state.isDragging = true;
  state.dragMoved = false;
  state.dragStartX = e.clientX;
  state.dragViewStart = state.viewStart;
  state.dragViewEnd = state.viewEnd;
});

window.addEventListener("mousemove", (e) => {
  const rect = els.canvas.getBoundingClientRect();
  state.hoverX = e.clientX - rect.left;
  state.hoverY = e.clientY - rect.top;

  if (state.isCmapScan && state.cmap) {
    if (state.isDragging) {
      selectStimFromClientX(e.clientX);
    } else {
      draw();
    }
    return;
  }

  if (state.isDragging) {
    if (Math.abs(e.clientX - state.dragStartX) > 3) {
      state.dragMoved = true;
    }
    const plotW = Math.max(10, rect.width - 74 - 20);
    const span = state.dragViewEnd - state.dragViewStart;
    const dt = -((e.clientX - state.dragStartX) / plotW) * span;

    let newStart = state.dragViewStart + dt;
    let newEnd = state.dragViewEnd + dt;
    if (newStart < state.tMin) {
      newStart = state.tMin;
      newEnd = state.tMin + span;
    }
    if (newEnd > state.tMax) {
      newEnd = state.tMax;
      newStart = state.tMax - span;
    }
    state.viewStart = newStart;
    state.viewEnd = newEnd;
  }

  draw();
});

window.addEventListener("mouseup", (e) => {
  if (state.isDragging && !state.dragMoved && state.has3D && state.time) {
    const rect = els.canvas.getBoundingClientRect();
    const padLeft = 74;
    const padRight = 20;
    const plotW = Math.max(10, rect.width - padLeft - padRight);
    const localX = e.clientX - rect.left;
    if (localX >= padLeft && localX <= padLeft + plotW) {
      const frac = (localX - padLeft) / plotW;
      state.playTime = Math.min(state.tMax, Math.max(state.tMin, state.viewStart + frac * (state.viewEnd - state.viewStart)));
      syncPlaybackUI();
    }
  }
  state.isDragging = false;
});

els.canvas.addEventListener("mouseleave", () => {
  if (!state.isDragging) {
    state.hoverX = null;
    state.hoverY = null;
    draw();
  }
});

els.viewModeGroup.addEventListener("click", (e) => {
  const btn = e.target.closest(".seg-btn");
  if (!btn) return;
  setViewMode(btn.dataset.mode);
});

els.playBtn.addEventListener("click", () => {
  if (!state.has3D) return;
  setPlaying(!state.isPlaying);
});

if (els.stepBack10Btn) els.stepBack10Btn.addEventListener("click", () => stepStimulus(-10));
if (els.stepPrevBtn) els.stepPrevBtn.addEventListener("click", () => stepStimulus(-1));
if (els.stepNextBtn) els.stepNextBtn.addEventListener("click", () => stepStimulus(1));
if (els.stepFwd10Btn) els.stepFwd10Btn.addEventListener("click", () => stepStimulus(10));

els.speedSelect.addEventListener("change", () => {
  state.speed = parseFloat(els.speedSelect.value) || 0.02;
});

els.timeScrubber.addEventListener("input", () => {
  if (!state.has3D) return;
  if (state.isCmapScan && state.cmap) {
    const v = getActiveCmapVisit();
    state.stimIdx = Math.min(v.nStimuli - 1, Math.max(0, parseInt(els.timeScrubber.value, 10) || 0));
    state.stimFloat = state.stimIdx;
    syncPlaybackUI();
    draw();
    return;
  }
  state.playTime = parseFloat(els.timeScrubber.value);
  syncPlaybackUI();
  draw();
});

els.resetCamBtn.addEventListener("click", () => {
  if (scene3dController) scene3dController.resetCamera();
});

window.addEventListener("keydown", (e) => {
  const inControl = ["INPUT", "SELECT", "BUTTON"].includes(document.activeElement?.tagName);
  if (e.code === "Space" && state.has3D && !inControl) {
    e.preventDefault();
    setPlaying(!state.isPlaying);
  } else if (state.isCmapScan && !inControl && (e.key === "ArrowLeft" || e.key === "ArrowRight")) {
    e.preventDefault();
    const step = e.shiftKey ? 10 : 1;
    stepStimulus(e.key === "ArrowRight" ? step : -step);
  }
});

els.reloadBtn.addEventListener("click", loadRun);
els.resetViewBtn.addEventListener("click", resetView);
window.addEventListener("resize", () => {
  resizeCanvas();
  if (scene3dController && state.has3D && state.viewMode !== "2d") {
    scene3dController.resize();
  }
});

loadRun();
