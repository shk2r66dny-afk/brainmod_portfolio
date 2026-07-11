# EEG/QEEG Model-Readiness & Domain-Shift Dashboard

Interactive Streamlit portfolio piece built for the **Brainmod Limited — ML/AI
Pipelines Intern (EEG, QEEG & Clinical Data Systems)** application, by
**KONG Fung, Willson** (BSc Physics, The Chinese University of Hong Kong).

**Live demo:** `<PASTE YOUR STREAMLIT COMMUNITY CLOUD URL HERE AFTER DEPLOY>`

> **Honest scope.** This dashboard runs on **synthetic data only** — it is
> not trained or validated on real EEG/QEEG or clinical data, and nothing
> here is a diagnostic claim. It is a self-contained demonstration of the
> *methodology* (FFT-based signal processing, subject-wise validation,
> domain-shift auditing, data schemas, and research-only NLP extraction),
> built to show direct transfer from an independently validated physics
> project. See **[`PROJECT_NOTE.md`](PROJECT_NOTE.md)** for that real
> project's actual validation numbers and limitations.

## What this repo demonstrates (mapped to the JD)

| JD category | Where it's shown |
| :--- | :--- |
| **Signal processing / EEG, biosignal, noisy sensor data** | `core/eeg_sim.py` — synthetic multi-channel EEG epochs, FFT bandpass + 50 Hz notch filtering, relative QEEG band-power extraction. Dashboard Tab 1. |
| **ML / baseline modeling & validation** | `core/baseline_model.py` — interpretable logistic-regression baseline, **subject-wise train/test split** (no epoch leakage), explicit in-domain vs. out-of-domain (domain-shift) evaluation. Dashboard Tab 2. |
| **Data pipeline / lightweight MLOps** | `core/schema.py` — pilot-data dictionary, model-card generator, dataset version hashing for reproducibility. Dashboard Tab 3. |
| **NLP / structured extraction / clinical notes** | `core/nlp_extract.py` — regex-based structured extraction from free-text session notes, with a negation guard (e.g. "no dizziness"), explicitly framed research-prototype-only. Dashboard Tab 4. |
| **Explain model limitations, avoid overclaiming** | `PROJECT_NOTE.md` + the "About & Limitations" tab (Tab 5) + `tests/test_no_leakage.py`. |

Everything above is generated **live** by the app (no static sample data
checked into the repo) so a reviewer can change the sliders/text and see the
pipeline re-run in real time.

## Further examples (coursework this dashboard is adapted from)

- **PHYS3061 Final Project** — *Active Quasicrystal Swarm*: a 4,500-line
  parallel C++17 engine (Euler-Maruyama & Stochastic Heun SDE solvers) paired
  with a NumPy/pandas/SciPy pipeline that reconstructs 2D phason fields from
  noisy order-parameter data via 3D FFTs — the same spectral-decomposition
  logic as this dashboard's QEEG band-power tab. Full validation and
  limitations write-up: [`PROJECT_NOTE.md`](PROJECT_NOTE.md).
- **Clinical Bridge HK** — a pandas ETL pipeline achieving 100% schema
  conformity across Hong Kong's 18 districts, with authored SOPs and data
  dictionaries and a Dash/Plotly multi-page dashboard.
- Additional coursework notebooks (PHYS1712 experimental error-propagation
  labs, PHYS3061 numerical-methods portfolio) available on request.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Run tests

```bash
pip install pytest
pytest tests/ -v
```

## Repo structure

```
brainmod_portfolio/
├── app.py                    # Streamlit UI (5 tabs)
├── core/
│   ├── eeg_sim.py             # synthetic EEG + FFT preprocessing + QEEG band power
│   ├── baseline_model.py      # subject-wise split, baseline model, domain-shift check
│   ├── nlp_extract.py         # regex/negation-aware structured extraction
│   └── schema.py               # data dictionary + model card + dataset hashing
├── tests/
│   └── test_no_leakage.py     # subject-wise split + negation-guard regression tests
├── PROJECT_NOTE.md            # one real project: what I built, how validated, limitations
├── requirements.txt
└── README.md
```

## Contact

KONG Fung, Willson · 1155247901@link.cuhk.edu.hk · linkedin.com/in/willsonkong
