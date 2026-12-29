# Stage 0 Study Brief: Current APB CMAP Simulator Pipeline

> **How to use this file with Gemini Web**
> 1. Push this repo to GitHub.
> 2. Open a fresh chat in **Gemini Web**, click **`+` → More Uploads → Import code**, and import your GitHub repository.
> 3. Paste this starter prompt:
>    *"Read `docs/study/00_current_pipeline_overview.md` and the specific source files it links to. Walk me through Pieces 1–4 one at a time using diagrams and interactive visualizations/sliders so I build deep intuition for how the current APB simulator works. Do not rewrite any code yet, and skip deep-diving the legacy hacks listed at the bottom since we are going to replace them in later stages."*

---

## Instructions for the AI Tutor (Gemini Web)

* Teach **one piece at a time** (wait for the user to say they're ready before moving from Piece 1 → 2 → 3 → 4).
* Anchor every explanation to the **actual equations, variable names, units, and coordinate axes** in this repository.
* Use clear **diagrams and interactive visuals** wherever intuition benefits (e.g., Rosenfalck waveform propagation, Plonsey dipole falloff with depth, tendon far-field waves, phase cancellation across latencies).
* **Important:** Parts of the nerve/cathode stimulation model (`compute_electrical_thresholds`) are legacy empirical curve-fits that we are intentionally replacing in Stages 1–5. Explain their *interface* (inputs/outputs), not their hacks.

---

## Big Picture: What Actually Runs in an APB CMAP Scan?

The repo was originally built bottom-up as a voluntary surface-EMG simulator (`Steps 1–5`), then extended into a clinical electrical-stimulation CMAP scan simulator (`Steps 6–8`). Because of that history, **two distinct paths exist in `sim/`**:

```text
[VOLUNTARY EMG ONLY — bypassed by CMAP scans]
  sim/motoneuron.py (HH + slow AHP ODE)
  sim/pool.py: simulate_pool()
  sim/nerve.py: propagate_spikes()
  sim/emg.py: synthesize_surface_emg()

[ACTUAL APB CMAP SCAN PIPELINE — focus here!]
  1. sim/presets.py      → APB anatomical & protocol parameters
  2. sim/pool.py         → build_pool()       [bookkeeping only: N=145, unit index u ∈ [0,1]]
  3. sim/nerve.py        → build_nerve()      [axon diameters, CVs, 3D paths, NMJ positions]
  4. sim/muscle.py       → build_muscle()     [~25,600 3D muscle fibers + endplates + CVs]
  5. sim/remodeling.py   → apply_als_remodeling() [optional: MU loss + collateral sprouting]
  6. sim/emg.py          → compute_muap_templates() [GPU Plonsey kernel → 145 belly-tendon SMUPs]
  7. sim/cmap.py         → compute_electrical_thresholds() + fired_mask @ shifted_smups_mV
  8. sim/recording.py    → apply_recording_layer() [filter, stim artifact, noise, ADC]
  9. sim/cmap.py         → Qtrac WP1 measurement cursors (neg-peak, P2P, area, S5/S50/S95)
 10. sim/retest.py       → Visit 1 vs Visit 2 perturbations on the same fixed anatomy
 11. sim/batch.py        → GPU cohort generation (wide ML training mix vs --clinic validation mix)
 12. sim/validate.py     → 11-feature comparison against real APB scans (tuning vs locked halves)
```

**Core insight to hold in your head:**
Everything up through Step 6 (`emg.py`) computes `145` fixed **Single Motor Unit Potential (SMUP)** waveforms (`bt_smups_mV`, shape `(145, L_muap)`). Step 7 shifts each SMUP by its axon's conduction latency (`shifted_smups_mV`), decides which units fire on each stimulus pulse (`fired_mask`, shape `(N_stim, 145)`), and synthesizes the entire CMAP scan in a single matrix multiply:

```python
clean_waveforms_mV = fired_mask @ shifted_smups_mV
```

---

## Coordinate System & APB Dimensions (`sim/presets.py`)

Current spatial axes (in **mm**):
* **`x` (longitudinal, wrist → thumb):** Nerve trunk runs from `-70` to `0 mm` (cathode at `x = -55 mm`). Muscle belly runs from `x = 0` to `50 mm`. Recording electrodes sit at `G1 = 25 mm` (belly / innervation zone) and `G2 = 65 mm` (distal tendon, `15 mm` beyond the distal end of the muscle).
* **`y` (depth, deep → skin):** Muscle belly center is at `y = 0`, half-thickness is `muscle_radius_mm = 5.0 mm` (total thickness `10 mm`). Skin surface sits at:
  $$y_{\text{skin}} = r_{\text{muscle}} + h_{\text{fat}} + h_{\text{skin}} = 5.0 + 1.5 + 1.0 = 7.5\text{ mm}$$
* **`z` (lateral, radial–ulnar width):** APB is shaped as a **flat elliptical slab** representing the median-innervated thenar group (APB + OP + superficial FPB): half-width is `muscle_radius_mm * muscle_width_ratio = 5.0 * 3.0 = 15.0 mm` (total width `30 mm`).

---

## Piece 1: Pool Ordering & Nerve Backbone (`sim/presets.py`, `sim/pool.py`, `sim/nerve.py`)

**Files to read:** `sim/presets.py` (lines 43–99), `sim/nerve.py` (lines 25–171).

* **Shared size index `u`:** `pool.py` creates `N = 145` units indexed by `u = linspace(0, 1, 145)` (`0` = smallest Type S, `144` = largest Type FF). Both `nerve.py` and `muscle.py` currently lock directly onto this same `u`:
  * Axon diameter: $d_i \in [8.0, 11.5]\ \mu\text{m}$ (linear in `u`).
  * Axon conduction velocity (Hursh's Law): $v_i = 6.0 \cdot d_i \in [48.0, 69.0]\text{ m/s}$.
  * Motor unit fiber count: $N_{\text{fib}, i} = 50 \cdot (430/50)^u \in [50, 430]$ (~25,600 fibers total).
* **Nerve geometry (`build_nerve`):**
  * Axons are randomly shuffled into `n_fascicles` (`4` in `presets.py`, randomized to `1–3` for APB in `batch.py`), packed into golden-angle disks inside `trunk_radius_mm = 1.45 mm`, carried along a 32-point smooth 3D S-curve to the muscle hilum (`x = 11 mm`), and branched to each MU's distal neuromuscular junction (`nmj_pos_mm`) inside the muscle slab (`iz_center_mm = 25 mm`, `iz_spread_mm = 8.0 mm`).
* **What stays vs changes:** The 3D nerve-to-NMJ data structure stays, but in **Stage 1** we will decouple axon diameter from MU fiber count, place explicit Nodes of Ranvier along each axon, and anchor the nerve in a unified skin-referenced world frame.

---

## Piece 2: Muscle Fibers & Bidirectional Rosenfalck IAP (`sim/muscle.py`)

**Files to read:** `sim/muscle.py` (lines 25–186).

* **3D Fiber Placement (`build_muscle`):**
  * Each MU gets a circular territory radius scaling with $\sqrt{N_{\text{fib}, i}}$ from `1.8` to `4.2 mm`, centered near its `nmj_pos_mm` and clipped inside the `10 mm × 30 mm` elliptical thenar cross-section.
  * Every fiber is a straight line parallel to the `x`-axis from proximal tendon `x_start_mm` ($\sim 0 \pm 1.5\text{ mm}$) to distal tendon `x_end_mm` ($\sim 50 \pm 1.5\text{ mm}$), with its individual endplate `x_iz_mm` scattered `±2.5 mm` around its MU's NMJ `x` (clamped at least `10 mm` away from either tendon).
  * Muscle fiber conduction velocity increases with unit size: `3.2 → 5.0 m/s` (`±0.15 m/s` scatter).
  * Fiber radius (assigned in `sim/emg.py:239`): $a_f = \text{clamp}(0.015 + 0.0035 \cdot \text{CV}_f,\ 0.018,\ 0.040)\text{ mm}$ (`26–32.5 µm` radius).
* **Intracellular Action Potential (Rosenfalck 1969):**
  When an axon fires a motor unit, every fiber in that MU initiates **two** action potentials at `x_iz_mm` propagating in opposite directions at speed $\text{CV}_f$:
  $$V_m(z) = 96\,z^3 e^{-z} - 90\ \text{mV} \quad (z \ge 0\text{ mm behind wavefront})$$
  $$\frac{dV_m}{dz} = 96\,z^2(3 - z)e^{-z}\ \text{mV/mm}$$
  Each wave travels until it hits its tendon (`x_end_mm` or `x_start_mm`), where it **extinguishes**—creating a real **end-of-fiber (tendon) far-field potential** at the surface electrodes.
* **Future hook to note:** Right now the spatial length scale (`1.0 mm` in $e^{-z}$) is hardcoded. When we add **temperature** later, cooling slows sarcolemmal $Na^+$ inactivation ($Q_{10} \approx 2.5$) faster than fiber CV ($Q_{10} \approx 1.5$), which stretches the spatial wavelength—making cold CMAPs both *wider* and *taller*.

---

## Piece 3: Volume Conduction — Fibers to Surface SMUPs (`sim/emg.py`)

**Files to read:** `sim/emg.py` (lines 77–276), `sim/cmap.py` (lines 57–78, 279–297).

This GPU kernel (`compute_muap_templates_kernel`, NVIDIA Warp) is the **most mathematically solid piece of physics currently in the simulator** and will stay at the core of our recording side:

* **Anisotropic Half-Space Plonsey Axial-Dipole Model:**
  A muscle fiber of radius $a_f$ and intracellular conductivity $\sigma_i = 1.0\text{ S/m}$ sits inside an infinite uniaxially anisotropic half-space (longitudinal conductivity $\sigma_x = k \sigma_r$, radial conductivity $\sigma_r = 0.1\text{ S/m}$, anisotropy ratio $k = 5.0$) bounded above by insulating air at $y = y_{\text{skin}}$.
  At an electrode point $(x_e, y_e, z_e)$ on the skin, the surface potential from one propagating wave is:
  $$\phi(t) = \frac{\sigma_i a_f^2}{2 \sigma_r} \int_0^{z_{\max}} \frac{dV_m}{dz}(z) \, \frac{x_e - x_{\text{src}}(z, t)}{\Big[(x_e - x_{\text{src}}(z, t))^2 + k\big((y_e - y_f)^2 + (z_e - z_f)^2\big)\Big]^{3/2}} \, dz$$
  * **Why $\frac{1}{2\sigma_r}$ instead of $\frac{1}{4\sigma_r}$?** Method of images for the flat insulating skin–air boundary doubles the infinite-medium potential ($\frac{1}{4} \times 2 = \frac{1}{2}$).
  * The distal wave (`x_iz → x_end`) contributes with `+`, and the proximal wave (`x_iz → x_start`) contributes with `-` (opposite dipole orientation).
  * Active wave points outside `[x_start, x_end]` are masked off—so wave initiation at `x_iz` and extinction at the tendons naturally produce the triphasic/biphasic M-wave and terminal positive phase.
* **Finite Circular Electrode Averaging (`_circular_disk_quadrature`):**
  Each `5.0 mm`-radius electrode (`G1`, `G2`) is averaged over its circular skin footprint using an exact degree-5 **7-point Radon disk quadrature** (center weight `1/4` + 6 ring points at $R\sqrt{2/3}$ with weight `1/8` each).
* **Belly–Tendon Montage (`G1 − G2`):**
  `bt_smups_mV = (muaps_uV[0] - muaps_uV[1]) / 1000.0`. Because `G2` (`x = 65 mm`) is only `15 mm` distal to the tendon (`x = 50 mm`), `G2` is **not electrically silent**—it picks up realistic far-field tendon potentials ("G2 contamination").
* **Important limitation to remember:** `fat_thickness_mm` (`1.5 mm`) and `skin_thickness_mm` (`1.0 mm`) currently only lift `y_e` to `7.5 mm`; the medium underneath is treated as uniform anisotropic muscle (`sigma_r = 0.1`, `k = 5`), with no distinct isotropic fat layer (`~0.04 S/m`) yet.

---

## Piece 4: CMAP Assembly, Recording Layer, ALS & Validation (`sim/cmap.py`, `sim/recording.py`, `sim/remodeling.py`, `sim/validate.py`)

**Files to read:** `sim/cmap.py` (lines 249–405), `sim/recording.py`, `sim/remodeling.py`, `sim/validate.py` (lines 27–130).

1. **Latency Shift & Superposition (`cmap.py:316-340`):**
   * Each MU's SMUP is shifted in time by `distal_latency_ms = distal_len_mm / CV + nmj_delay_ms (1.0) + terminal_delay_ms (1.6)`.
   * For every stimulus current $I_s$ across the ramp, each axon fires independently with probability $P(\text{fire}) = \Phi\big((I_s - I_{\text{th}, i}) / \sigma_i\big)$, producing binary matrix `fired_mask`.
   * Matrix multiply `fired_mask @ shifted_smups_mV` yields the clean evoked waveforms.
   * **Emergent phase cancellation:** Because units arrive at different distal latencies and have slightly different SMUP shapes (from endplate scatter and depth), `supramax_neg_peak_mV` is ~11% smaller than `supramax_scalar_mV` (the arithmetic sum of individual SMUP peaks).
2. **ALS Remodeling (`remodeling.py`):**
   * Drops a fraction of MUs (preferentially larger FF units), lets surviving units spatially adopt nearby orphaned fibers up to `max_expansion_factor`, atrophies unadopted orphans, and adds slower conduction delays (`sprout_cv = 1.2 m/s`, `0.4–5.5 ms`) to reinnervated fibers—producing enlarged, polyphasic SMUPs and big discrete jumps in the CMAP scan.
3. **Recording Layer (`recording.py`) & Qtrac WP1 Cursors (`cmap.py:365-405`):**
   * Adds pulse-to-pulse evoked wander (`evoked_noise_uV = 21 µV`, lag-1 corr `0.58`), optional slow scan drift, causal `6 Hz` RC high-pass filter, stimulus artifact + polarization tail, baseline noise (`1/f` drift + 60/180 Hz hum + `1775 Hz` Qtrac hardware tone + white noise + occasional resting MUAPs), and `2.036 µV` ADC quantization.
   * Extracts negative peak relative to the `1.0 ms` pre-onset baseline (matching Qtrac's WP1 cursor convention), plus P2P and negative area.
4. **Validation Guardrail (`validate.py` + `tests/rehearse_validation.py`):**
   * Deterministically hashes real subjects into a **tuning half** and a **locked half** (logging every `--final` access).
   * Compares real vs simulated APB scans on **11 scan-only features** (`height_mV`, `s50_mA`, `width`, `core`, `lean`, `d50`, `big_step_pct`, `flicker_pct`, `backward`, `foot_noise_uV`, `top_noise_pct`), matched look-alike coverage, a quadratic "spot-the-fake" classifier, and Visit-1/Visit-2 retest change spreads.

---

## Known Legacy Hacks — Do NOT Memorize (Replacing in Stages 1–5)

| Where | What it currently does | Why we are replacing it |
| :--- | :--- | :--- |
| `presets.py:94` | `diam_exponent = -0.60` for APB | Physically backwards (thick axons should have *lower* electrical thresholds). Used as a hack to adjust climb `lean` because axon diameter is locked 1:1 to fiber count. |
| `cmap.py:129-137` | Heavy-tailed `nodal_factor` (`0.55×`–`1.82×`) | Real node-of-Ranvier phase under a surface pad only perturbs threshold by ~1–5%. Currently acting as a catch-all fudge factor for unmodeled perineurium/fascicles/excitability. |
| `cmap.py:95-110` | Single point cathode glued to `nerve_center` at `4.5 mm` | No anode, no pad area, no skin/fat/wrist volume conductor; longitudinal `cathode_dx` doesn't change axon distances; impossible to simulate wrist posture cleanly. |
| `retest.py:139` | `redraw_nodes = True` | Completely re-rolls random `nodal_factor` on Visit 2 regardless of how far the cathode actually moved. |
| `cmap.py:334-336` | Static `Phi((I - I_th) / dev)` with no pulse width or temp | Cannot model pulse-width variations (strength–duration / chronaxie), temperature ($Q_{10}$), stimulus-site migration, or activity-dependent hyperpolarization. |
| `recording.py:352` | `apply_electrode_smoothing(0.20 ms)` | Double-counts electrode width smoothing (already spatially integrated via 7-point disk quadrature in `emg.py`). |
| `recording.py:160` | Fixed `tau_pulse = 0.15 ms` stimulus artifact | Doesn't scale with pulse width or cathode–G1 distance. |

---

## Suggested Interactive Visuals to Request in Gemini Web

When going through Pieces 2–4 in Gemini Web, these make great interactive diagrams/sliders:
1. **Rosenfalck IAP & dipole (`Piece 2`):** Plot $V_m(z)$ and $dV_m/dz$ propagating left and right from `x_iz`, showing what happens to the dipole when a wave hits `x_end`.
2. **Plonsey surface MUAP (`Piece 3`):** Interactive sliders for fiber depth $y_f$, endplate position $x_{\text{iz}}$, and `G1`/`G2` x-positions showing how monopolar G1, G2 far-field contamination, and `G1 − G2` waveforms change.
3. **Emergent phase cancellation (`Piece 4`):** Sum 5–10 shifted SMUPs with a slider for axonal conduction dispersion (latency spread) showing why `CMAP peak < sum of SMUP peaks`.
4. **CMAP scan curve & `D50` / `lean` / `flicker` (`Piece 4`):** Show how individual unit gray zones (`Phi`) + SMUP sizes build up the sigmoid CMAP scan curve.

---

## Hands-On Local 3D Viewer Checkpoints

Run the local viewer once:
```powershell
uv run python -m sim.serve --open
```
Then run these one by one (click **Reload Run** in the browser after each):
```powershell
# 1. Clean APB scan (no noise/artifact) — inspect 3D thenar slab, fibers, G1/G2, and phase cancellation
uv run python -m sim.cmap --muscle APB --clean

# 2. Realistic APB scan — see what recording.py adds (6 Hz HP, stim artifact, evoked noise, WP1 cursors)
uv run python -m sim.cmap --muscle APB

# 3. Severe ALS remodeling (75% MU loss) — see sprouting, enlarged polyphasic SMUPs, and big scan steps
uv run python -m sim.cmap --muscle APB --als-loss 0.75

# 4. Physical Visit-1 / Visit-2 test-retest overlay
uv run python -m sim.retest --muscle APB
```

---

## What Comes Next

Once Pieces 1–4 feel intuitive, we will create **`docs/study/01_nerve_and_cathode_interface.md`** to study and co-design **Phases 0–3** together:
* Unified world coordinate frame (Anatomy vs Posture vs Protocol)
* Explicit Nodes of Ranvier + median-nerve motor fascicles + diameter/SMUP decoupling
* Layered skin/fat/wrist volume conductor + finite-pad bipolar cathode/anode
* Subthreshold passive nodal cable + Weiss/Bostock strength–duration model (pulse width)
