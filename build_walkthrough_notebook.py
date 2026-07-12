"""Builds Physics_to_EEG_Walkthrough.ipynb: a narrated, self-contained notebook
that runs the exact same core/ modules as app.py and explains every result in
both physics (PHYS3061 Final Project) and EEG/QEEG terms.

Usage:
    python3 build_walkthrough_notebook.py        # writes the .ipynb via nbformat
    python3 - <<'PY'                              # then execute to embed outputs
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
path = "Physics_to_EEG_Walkthrough.ipynb"
nb = nbformat.read(path, 4)
ep = ExecutePreprocessor(timeout=300, kernel_name="python3")
ep.preprocess(nb, {"metadata": {"path": "."}})
nbformat.write(nb, path)
PY
"""

import nbformat as nbf

NB_PATH = "Physics_to_EEG_Walkthrough.ipynb"
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))


def code(text):
    cells.append(nbf.v4.new_code_cell(text))


md(r"""# From Phason Fields to Brainwaves: A Physics → EEG/QEEG Walkthrough

**KONG Fung, Willson** · BSc Physics, The Chinese University of Hong Kong
Companion notebook to the [EEG/QEEG Model-Readiness Dashboard](README.md) — built for the Brainmod Limited ML/AI Pipelines Intern application.

> **Scope.** Every result below is computed live from **synthetic data** (seeded, reproducible) using the exact modules that back the Streamlit dashboard (`core/`) — nothing here is trained or validated on real EEG/QEEG or clinical data, and nothing here is a diagnostic claim. See [`PROJECT_NOTE.md`](PROJECT_NOTE.md) for the real, independently-validated physics project this walkthrough is adapted from.

This notebook exists to answer one question a reviewer might have: *"You're a physics student — why should EEG/QEEG signal processing feel natural to you?"* Every section below answers that in two columns: what it means in my PHYS3061 Final Project, and what the identical mathematics means for EEG/QEEG.""")

md(r"""## 0. The Red Thread: One Equation, Two Domains

$$ P(f) = \left|\mathcal{F}\{x(t)\}\right|^2 $$

A Fourier transform turns a noisy **time-domain** signal into a **frequency-domain power spectrum** — separating structure (real oscillatory content) from stochastic noise, without needing to know in advance where the structure is.

| | Physics (PHYS3061 Final Project) | EEG / QEEG (this dashboard) |
| :--- | :--- | :--- |
| **Raw signal $x(t)$** | Simulated 2D order-parameter field of an active quasicrystal swarm, corrupted by thermal/stochastic noise | Scalp-electrode voltage, corrupted by sensor noise, 50 Hz mains hum, and eye-blink artifacts |
| **What $\mathcal{F}\{x(t)\}$ recovers** | The **phason field** — the hidden, slowly-varying structural order parameter | The **band-power spectrum** — delta/theta/alpha/beta/gamma oscillatory content |
| **How noise is removed** | Frequency-domain masking, checked against known synthetic ground truth | FFT bandpass (0.5–45 Hz) + narrow notch at 50 Hz |
| **Validation habit** | Numerical convergence bound (< 10⁻¹⁰) vs. analytical/synthetic ground truth | Subject-wise held-out split + explicit domain-shift audit (Part 2) |

Neither operation invents structure. Both merely reveal what's already present by suppressing frequencies known *a priori* not to be signal.""")

code(r"""import numpy as np
import pandas as pd
import io
import matplotlib
matplotlib.use("Agg")  # non-interactive backend (headless / sandbox safe)
import matplotlib.pyplot as plt
from IPython.display import display, Image

try:
    plt.style.use("/Users/willson/PHYS3061/styles/phys3061.mplstyle")
except Exception:
    pass

from core.eeg_sim import synth_epoch, bandpass_notch, band_powers, make_dataset, FS, T_EPOCH, BAND_NAMES
from core.baseline_model import subject_wise_split, fit_baseline, evaluate, domain_shift_report
from core.nlp_extract import extract_structured, EXAMPLE_NOTES
from core.schema import build_data_dictionary, build_model_card, dataset_hash

SEED = 20260704


def show_fig(fig):
    '''Render a matplotlib figure inline regardless of backend, so this
    notebook is self-contained on GitHub without needing sibling PNG files.'''
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    display(Image(data=buf.getvalue()))


print("Setup OK · random seed:", SEED)""")

md(r"""## 1. Signal Pipeline — FFT as the Universal Noise-Separator

**Physics framing.** In the Final Project, a 3D FFT reconstructs the 2D phason field from noisy, simulated order-parameter data — the field is recovered entirely in frequency space, then transformed back.

**EEG framing.** `core/eeg_sim.py` synthesizes a 4-second, 256 Hz multi-band EEG epoch (delta/theta/alpha/beta/gamma oscillations + 1/f-like background + sensor noise + 50 Hz mains hum + an occasional eye-blink artifact), then applies the same frequency-domain masking to bandpass-filter and notch out the mains hum.""")

code(r"""rng = np.random.default_rng(SEED)
raw0 = synth_epoch(rng, label=0, montage_noise=1.8)
clean0, freqs0, spec0 = bandpass_notch(raw0, FS)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(T_EPOCH, raw0, color="#9aa7b3", lw=1, label="Raw epoch (sensor noise + 50 Hz mains hum + occasional blink)")
ax.plot(T_EPOCH, clean0, color="#1f77b4", lw=1.8, label="FFT-filtered (0.5-45 Hz bandpass + 50 Hz notch)")
ax.set_xlabel("Time (s)")
ax.set_ylabel("Amplitude (a.u.)")
ax.set_title("Fig. 1 — One synthetic EEG epoch: raw vs. FFT-filtered")
ax.legend(loc="upper right", fontsize=9)
plt.tight_layout()
show_fig(fig)

print(f"Raw RMS: {np.sqrt(np.mean(raw0**2)):.3f}  |  Filtered RMS: {np.sqrt(np.mean(clean0**2)):.3f}")""")

md(
    r"""**Reading Fig. 1.** The raw trace (grey) is dominated by the 50 Hz mains-hum ripple and broadband sensor noise; the filtered trace (blue) recovers the underlying oscillatory structure by simply zeroing out frequency bins outside 0.5–45 Hz and within ±1.5 Hz of 50 Hz — an operation performed entirely by `core.eeg_sim.bandpass_notch`, identical in spirit to masking spurious frequency components before inverse-transforming a phason field."""
)

code(r"""raw1 = synth_epoch(rng, label=1, montage_noise=1.8)
clean1, _, _ = bandpass_notch(raw1, FS)
rbp0, _, _ = band_powers(clean0, FS)
rbp1, _, _ = band_powers(clean1, FS)

x = np.arange(len(BAND_NAMES))
width = 0.35
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(x - width / 2, [rbp0[b] for b in BAND_NAMES], width, label="label 0 (baseline)", color="#2c7fb8")
ax.bar(x + width / 2, [rbp1[b] for b in BAND_NAMES], width, label="label 1 (elevated theta/beta)", color="#de2d26")
ax.set_xticks(x)
ax.set_xticklabels(BAND_NAMES)
ax.set_ylabel("Relative band power")
ax.set_title("Fig. 2 — Relative QEEG band power: two synthetic conditions")
ax.legend()
plt.tight_layout()
show_fig(fig)

pd.DataFrame({"band": BAND_NAMES, "label_0": [rbp0[b] for b in BAND_NAMES], "label_1": [rbp1[b] for b in BAND_NAMES]})""")

md(r"""**QEEG relative band power.** Each band's contribution is normalized by total spectral energy in 0.5–45 Hz:

$$ \mathrm{RBP}_b = \frac{\displaystyle\int_{f\in b} P(f)\,\mathrm{d}f}{\displaystyle\int_{0.5\,\mathrm{Hz}}^{45\,\mathrm{Hz}} P(f)\,\mathrm{d}f} $$

**Reading Fig. 2.** `label 1` is a synthetic condition constructed with a 1.6× theta boost and a 0.7× beta reduction — a stand-in for the kind of **elevated theta/beta ratio** flagged in real QEEG normative-database screening. This is a *designed* synthetic marker, not a claim about any real clinical population; it exists so the baseline model in Part 2 has real signal to find.""")

md(r"""## 2. Baseline Model & Domain-Shift Audit

**Physics framing.** The Final Project cross-validates its phase-transition threshold two independent ways — Binder cumulants and the Lindemann melting criterion — before trusting either. Simpler baselines (Verlet/RK4 energy conservation) are always validated before adding complexity.

**EEG framing.** `core/baseline_model.py` fits the simplest interpretable classifier — logistic regression on 5 relative band-power features — with two guardrails the JD explicitly asks for:
1. **Subject-wise splitting**: epochs from the same subject are correlated, so the train/test split is done by *subject*, never by *epoch* (`tests/test_no_leakage.py` asserts zero overlap).
2. **Explicit domain-shift audit**: the same model is scored **in-domain** (held-out public-like subjects) and **out-of-domain** (a noisier, pilot-like montage) — a large ROC-AUC drop signals the model needs retraining/reframing before being trusted on Brainmod's own data.""")

code(r"""rng = np.random.default_rng(SEED)
public_df = make_dataset(rng, n_subj=40, tag="public", montage_noise=1.0)
pilot_df = make_dataset(rng, n_subj=10, tag="brainmod_pilot", montage_noise=1.8)

train_mask, test_mask = subject_wise_split(public_df, rng, train_frac=0.75)
model = fit_baseline(public_df.loc[train_mask])

acc_tr, auc_tr = evaluate(model, public_df.loc[train_mask])
acc_te, auc_te = evaluate(model, public_df.loc[test_mask])
acc_pi, auc_pi = evaluate(model, pilot_df)
gap, verdict = domain_shift_report(auc_te, auc_pi)

print(f"Public train      -> accuracy={acc_tr:.3f}  ROC-AUC={auc_tr:.3f}")
print(f"Public held-out   -> accuracy={acc_te:.3f}  ROC-AUC={auc_te:.3f}")
print(f"Pilot-like (OOD)  -> accuracy={acc_pi:.3f}  ROC-AUC={auc_pi:.3f}")
print(f"\nDomain-shift gap (held-out public -> pilot-like), delta ROC-AUC = {gap:+.3f}")
print(f"Model-readiness verdict: {verdict}")

groups = ["Public\n(train)", "Public\n(held-out)", "Pilot-like\n(OOD)"]
fig, ax = plt.subplots(figsize=(7, 4.5))
xpos = np.arange(len(groups))
ax.bar(xpos - 0.18, [acc_tr, acc_te, acc_pi], 0.35, label="Accuracy", color="#1f77b4")
ax.bar(xpos + 0.18, [auc_tr, auc_te, auc_pi], 0.35, label="ROC-AUC", color="#ff7f0e")
ax.axhline(0.5, color="gray", ls="--", lw=1)
ax.set_xticks(xpos)
ax.set_xticklabels(groups)
ax.set_ylim(0, 1.05)
ax.set_title("Fig. 3 — In-domain vs. out-of-domain (domain-shift check)")
ax.legend()
plt.tight_layout()
show_fig(fig)""")

md(
    r"""**Reading Fig. 3.** Accuracy and ROC-AUC on the public training subjects will always look strong — that's the easy number. The number that matters is the **held-out public vs. pilot-like gap**: a small gap says the model *provisionally* transfers; a gap past the threshold (here, 0.08 ROC-AUC) says retrain or reframe before deploying on Brainmod's own pilot data. This mirrors, in ML terms, the same discipline as validating a reconstruction against synthetic ground truth *before* trusting it on noisier real simulation output (see `PROJECT_NOTE.md`)."""
)

md(r"""## 3. Data Dictionary, Model Card & Reproducibility

**Physics framing.** Every physics lab report and simulation log in this portfolio documents its own assumptions and uncertainty explicitly — multi-variable error propagated in quadrature, R² ≥ 0.999 validated against an analytical solution, numerical convergence bounded below 10⁻¹⁰. Nothing is asserted without a stated tolerance.

**EEG framing.** `core/schema.py` applies the same discipline to an ML pipeline instead of a lab notebook: a **pilot-data dictionary** (what every field means before data collection starts), a **model card** (what the model is, how it was validated, and — critically — what it must *not* be used for), and a **dataset version hash** so every number in this notebook is traceable to an exact dataset snapshot.""")

code(r"""data_dict = build_data_dictionary()
model_card = build_model_card(40, acc_te, auc_te, acc_pi, auc_pi, gap, verdict)
ds_hash = dataset_hash(pd.concat([public_df, pilot_df]))

print(f"Dataset version hash: {ds_hash}  |  seed: {SEED}  |  "
      f"{len(public_df)} public epochs, {len(pilot_df)} pilot-like epochs")
display(data_dict)
display(model_card)""")

md(r"""## 4. Research-Only NLP Structured Extraction

**Physics framing.** A physicist's habit of never overclaiming a result beyond its validated scope applies just as much to language as to numbers.

**EEG framing.** `core/nlp_extract.py` is a dependency-free, regex-based stand-in for an LLM extraction prompt over free-text session notes — sleep hours, mood score, and adverse-event keywords, with a **negation guard** so "no dizziness" or "denies headache" are correctly *not* flagged. Every output is explicitly tagged `research_prototype_only`; this is a structured-extraction aid, never an autonomous diagnostic step.""")

code(r"""notes_df = pd.DataFrame([{"note": n, **extract_structured(n)} for n in EXAMPLE_NOTES])
display(notes_df)

negation_test = extract_structured("Client denies headache and dizziness; mood 9/10 after 8h sleep.")
print("Negation-guard check ->", negation_test["adverse_terms_detected"])
assert negation_test["adverse_terms_detected"] == "none", "negation guard regression"
print("OK: correctly did not flag explicitly-denied symptoms.")""")

md(r"""## 5. Honest Limitations — Both Projects

**PHYS3061 Final Project (real, independently validated — see `PROJECT_NOTE.md`):**
- Simulation engine is hardcoded 2D (memory layout, cell-lists, scalar heading angle) — 3D icosahedral quasicrystals need a structural rewrite, not a parameter change.
- Only orthogonal periodic boundaries are implemented — no shear (Lees–Edwards) or non-square boxes.
- Pair interactions are isotropic-only — no rigid bonds, anisotropic particles, or long-range forces.
- Shared-memory OpenMP + full-trajectory-in-RAM caps feasible particle count/duration.
- Validated against **synthetic, simulation-generated noise** — not real experimental sensor artifacts. This is the limitation most relevant to EEG/QEEG work, and exactly the domain-shift risk Part 2 of this notebook quantifies.

**This dashboard/notebook (research prototype, synthetic data only):**
- All EEG signals, subjects, and labels are synthetic — no real EEG/QEEG or clinical data was used or is claimed.
- The "elevated theta/beta" marker is a designed synthetic effect, not a validated clinical biomarker.
- The negation-guard NLP heuristic is deliberately simple — it will miss double negation, distant negation, and sarcasm.
- Model-readiness numbers (accuracy/ROC-AUC/domain-shift gap) describe *this synthetic pipeline's* behavior, not any claim about real EEG/QEEG model performance.""")

md(r"""---
**Links:** [`README.md`](README.md) (project index) · [`PROJECT_NOTE.md`](PROJECT_NOTE.md) (physics validation & limitations) · [`app.py`](app.py) (live Streamlit dashboard) · `tests/test_no_leakage.py` (regression tests)

*Built by KONG Fung, Willson for the Brainmod Limited — ML/AI Pipelines Intern (EEG, QEEG & Clinical Data Systems) application.*""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3"},
}

nbf.write(nb, NB_PATH)
print(f"Wrote notebook: {NB_PATH}  ({len(cells)} cells)")
