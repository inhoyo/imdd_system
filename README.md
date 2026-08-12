# LUXONNIC IMDD O-Band Transceiver Simulator

A physically-grounded PAM4 IMDD (Intensity Modulation / Direct Detection)
transceiver simulator: Tx DSP → DAC → laser → modulator → fiber →
photodetector/TIA → ADC → Rx DSP → FEC analysis, plus a physically-constrained
model of a PNP-PIC (Photonic Neural Processor) optical equalizer — an
MZI-based tapped-delay-line FIR filter operating on the complex optical field
before the photodetector.

**Purpose**: produce numbers defensible in front of a customer's system
architect and in technical due diligence. Correctness and traceability
outrank features, aesthetics, and hitting any particular result. See
`NON-NEGOTIABLE ENGINEERING RULES` below — every block in this codebase is
written to them.

## Quick start

```bash
pip install -r requirements.txt
python run_simulation.py --scenario config/scenarios/dr_1310nm_2km.yaml
python run_simulation.py --scenario config/scenarios/cwdm_1270nm_40km.yaml --pnp --pnp-position pre_pd
python run_simulation.py --sweep channel.fiber_length_km --sweep-values 2,10,20,40
pytest tests/ -q
```

Each run writes `results/runs/<timestamp>_<git-hash>/` with `manifest.json`
(resolved config + provenance), `summary.txt` (human-readable report,
including every physics-check warning raised), `metrics.json`, and `plots/`.

## Provenance of this codebase

The build specification this repo was written against was truncated
mid-sentence in §6.9 (Photodetector), before §7 (Metrics), §8 (PNP physics),
§9 (training/passivity), §10 (BER alignment), §11 (tests), and the
README/requirements content ever arrived. Per an explicit instruction from
the requester, everything from that point on — the photodetector/TIA noise
model, the PNP-PIC's physical implementation model and training algorithms,
the metrics suite, the plotting/simulation/CLI layers, and the test suite —
was **designed from scratch**, held to the same standard as the sections
that *were* fully specified (cited formulas, no tuned constants, documented
approximations). Anywhere this happened, the module's docstring says so
explicitly and explains the reasoning, rather than presenting an invented
design as if it were normative. A few config fields not present in the
original §5.2 YAML skeleton were added where a described feature had no
knob to control it (e.g. `simulation.bit_source`, `channel.pmd_coeff_ps_sqrtkm`,
`channel.eam_*`, `core.rng`'s `pnp_training` stream) — each is commented
in-place explaining why.

## Non-negotiable engineering rules (R1–R10)

These override every other consideration and are enforced throughout:

- **R1** Never tune to a target. Every numeric constant is a physical
  constant, a config parameter, or derived in-line from a cited equation.
- **R2** No unsimulated results. Nothing is printed/plotted that wasn't
  actually computed from simulated data; model-based estimates (e.g. the RS
  semi-analytic post-FEC BER) are always labeled as such with their
  assumptions.
- **R3** Physical self-consistency: wavelength/dispersion/slope/attenuation
  must come from the same physical fiber/band, asserted at config load.
- **R4** Units/domain discipline: every `Signal` carries an explicit
  domain/units tag; every block asserts its expected input domain.
- **R5** Statistical honesty: every BER carries its error count and a 95%
  Clopper-Pearson CI; <20 errors is flagged LOW-CONFIDENCE.
- **R6** No train/test leakage: adaptive blocks (Tx FFE, Rx FFE/DFE, PNP
  weights) train only on the preamble; BER is counted only on the disjoint
  payload.
- **R7** Reproducible, matched randomness: every noise source has its own
  named `numpy.random.Generator` stream, derived order-independently from
  the master seed (see `core/rng.py`) — toggling any block on/off cannot
  perturb another block's noise realization.
- **R8** Report negative results: the PNP-PIC block is reported honestly
  even where it doesn't help (see "Honest findings from this build" below).
- **R9** Fail loudly: `core/checks.py`'s `PhysicsCheck` framework raises
  (error severity) or warns (warn severity) on every violated invariant;
  there is no unconditional "success" message.
- **R10** Cite the formula: every physics computation's docstring names the
  equation, symbols, and a reference; approximations are named `*_approx`
  and their deviation documented.

## Repository structure

```
core/           Signal dataclass, domain/unit enums, RNG registry, physics-
                check framework, physical constants, shared DSP utilities,
                typed config loader + §5.3 physical-consistency validation
transmitter/    bit source (PRBS13Q/31Q/random) -> Gray PAM4 mapper -> RRC/RC/
                NRZ pulse shaper -> Tx DSP (arcsine linearizer + pre-emphasis
                FFE) -> DAC (clip/quantize/ZOH/jitter/analog BW)
channel/        CW laser (RIN, phase noise) -> MZM/EAM modulator (chirp,
                E-O bandwidth) -> fiber (CD via FFT all-pass filter, optional
                SPM, attenuation) -> photodetector/TIA (shot/TIA/dark noise)
receiver/       ADC -> timing recovery (Gardner/Mueller-Muller/ideal) -> FFE
                (T/2, LMS) -> MLSE (Viterbi) or DFE (mutually exclusive, see
                receiver/equalizer.py) -> slicer (RLM or fixed thresholds) ->
                FEC analyzer (KP4/KR4 margin + RS semi-analytic model)
pnp/            PNP-PIC optical equalizer: physical implementation model
                (waveguide/splitter/phase-shifter loss, fab tolerances),
                LS/gradient/SPSA training, the passive tapped-delay-line FIR
                itself, and an electrical-domain ablation control
metrics/        BER + Clopper-Pearson + Q-factor, eye metrics, TDECQ_approx,
                link-budget assembly, top-level compute_metrics()
plots/          LUXONNIC dark theme, plot generation from already-computed data:
                one eye diagram PER DSP STAGE (Tx pulse shaping -> TxDSP ->
                DAC -> modulator -> fiber -> photodetector -> ADC -> timing
                recovery -> FFE, each captured in-place by that block via
                `core.dsp_utils.capture_eye_trace`, so you can see exactly
                where in the chain an impairment closes the eye -- e.g. the
                CD-dominated 40 km scenario's eye is clearly open right after
                the modulator and fully closed right after the fiber). DFE
                and MLSE run at 1 sample/symbol (post-FFE strobe), so there's
                nothing between symbols to draw an eye trace from without
                fabricating it (R2) -- the Rx decision-variable histogram is
                the correct post-DFE/MLSE analogue instead. Also: an
                optical-field constellation, PSD, link budget, and BER summary
simulation/     pipeline runner (assembles the full block order incl. the
                three PNP insertion points) and parameter sweeps
tests/          pytest suite: analytic formula checks, passivity/null-
                hypothesis checks, alignment/reproducibility, pipeline smoke
```

## Honest findings from this build

The provided `config/default_config.yaml` values (100 GBaud PAM4,
`modulator_Vpi_V=3.5` against `dac_fullscale_Vpp=1.8`, `dac_bw_3dB_Hz=4.5e10`
and `modulator_bw_3dB_Hz=4.0e10` against a ~55 GHz occupied bandwidth) do
**not** hit the 2.4e-4 KP4 threshold in this simulator — measured pre-FEC
BER on the DR-class 2 km baseline is ~4.9%, and the semi-analytic FEC model
reports certain block failure. Diagnosing rather than tuning (R1):

1. **Modulator extinction ratio is low (~2.8 dB)**: the available drive
   swing (0.9 V half-swing) is well under what `2*Vpi=7 V` would need to
   traverse the MZM's full transfer function, even after arcsine
   linearization (which achieves RLM≈0.996 — very linear — over the range
   it *can* reach). This is a real consequence of the given Vpi/Vpp pairing,
   not a linearizer bug.
2. Given (1), thermal (TIA) noise remains the dominant *noise* term as the
   config's own comment expects (`metrics/link_budget.py` confirms it
   directly from simulated data), but the compressed OMA leaves much less
   margin against it than the config's inline BER expectation assumed.
3. **The PNP-PIC's default ("worst case") splitter/combiner insertion loss
   model** — `2*10*log10(n_taps)` ≈ 18 dB for 8 taps — dominates any
   ISI-cancellation benefit it provides pre-PD on the CD-affected long-reach
   scenario. With that loss zeroed out (an idealized, explicitly-labeled
   comparison, not a "real" config), the PNP block is confirmed to behave as
   a correct near-identity pass-through when there is little ISI to correct.
   **This is reported plainly per R8, not hidden**: a real PNP-PIC fan-out
   architecture's own insertion loss is a legitimate, first-order design
   constraint, and this simulator surfaces it rather than assuming it away.

None of the above were "fixed" by adjusting a scaling constant. If you
believe different device parameters are appropriate (a larger drive swing,
lower splitter/combiner loss from a more efficient PIC layout, etc.), change
those config values directly — the simulator will report whatever the
physics of the new values imply.

## Known approximations (R10)

- **Bessel-Thomson analog filters** are designed digitally
  (`scipy.signal.bessel(..., analog=False)`), not as true continuous-time
  prototypes bilinear-mapped by hand; valid for the f_3dB << Nyquist regime
  used throughout (`core/dsp_utils.bessel_lowpass_approx`).
- **Clock jitter** uses a first-order Taylor/Farrow-1 approximation, valid
  for jitter ≪ one sample period (`core/dsp_utils.apply_timing_jitter_approx`).
- **PRBS13Q/31Q** use standard maximal-length LFSR tap sets, not verified
  bit-exact against the ITU-T O.150 reference sequences (`transmitter/bit_source.py`).
- **Timing recovery** (Gardner/Mueller-Muller) is implemented as a one-shot
  grid search over the preamble for the best constant fractional-sample
  phase, not a recursive NCO tracking loop — correct because this simulator
  has no symbol-clock frequency-offset impairment to track
  (`receiver/timing_recovery.py`).
- **FFE/DFE/MLSE composition**: FFE trains first and always runs; DFE and
  MLSE are mutually exclusive (MLSE takes priority when both are enabled) —
  cascading full decision-feedback ISI cancellation and Viterbi
  re-estimation of the same ISI would be redundant (`receiver/equalizer.py`).
- **TDECQ_approx** reports an eye-closure-penalty-style number in dB but is
  **not** standards-conformant (no reference 5-tap equalizer, no stressed-
  receiver methodology) — `metrics/tdecq.py`.
- **Eye width / bathtub curve are not computed as numeric metrics** — they'd
  need a densely oversampled *post-equalization* trace, which this
  pipeline's symbol-rate FFE/DFE/MLSE output doesn't retain. Reported as
  `None` with an explanation in `metrics/eye.py`, never fabricated. (This is
  separate from the *visual* per-stage eye diagram PNGs in `plots/`, which
  are all pre-equalization/pre-final-decimation and don't need that trace —
  see `core.dsp_utils.capture_eye_trace`.)
- **PMD** is logged as an analytic DGD estimate (`PMD_coeff*sqrt(L)`) but
  not applied to the field; `polarization_mode='jones'` raises
  `NotImplementedError` rather than silently approximating full PMD
  (`channel/fiber.py`).
- **EAM modulator path** is implemented per the §6.7 transmission formula
  but exercised by none of the four provided scenarios (all use MZM); its
  extra config knobs (`channel.eam_*`) are a self-designed extension with
  representative, not calibrated, defaults.

## Future work (explicitly out of scope, not silently skipped)

- Directly-modulated laser (DML) source (§4 note in the original spec).
- Active (non-passive) PNP nonlinearity options — would need a gain/
  absorption device model, e.g. SOA saturation dynamics (`pnp/nonlinearity.py`).
- Full 2×2 Jones-matrix PMD propagation (`channel/fiber.py`).
- Standards-conformant TDECQ (reference equalizer + stressed-receiver
  procedure) and a dense-trace eye/bathtub measurement.
