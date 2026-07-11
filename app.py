"""EEG/QEEG Model-Readiness & Domain-Shift Dashboard (portfolio prototype).

Interactive Streamlit companion to the PHYS3061 Final Project (3D-FFT
phason-field reconstruction, SDE solvers) and the Brainmod Limited
job-profile-analysis simulation. Every number on this page is generated
live, from synthetic data, with a fixed default seed for reproducibility.

See PROJECT_NOTE.md for the real (non-synthetic) physics project this
dashboard is adapted from, including its actual validation numbers and
documented limitations, and README.md for the honest scope of this
prototype.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.eeg_sim import synth_epoch, bandpass_notch, band_powers, make_dataset, FS, T_EPOCH
from core.baseline_model import subject_wise_split, fit_baseline, evaluate, domain_shift_report
from core.nlp_extract import extract_structured, EXAMPLE_NOTES
from core.schema import build_data_dictionary, build_model_card, dataset_hash

st.set_page_config(page_title="EEG/QEEG Model-Readiness Dashboard", layout="wide", page_icon="\U0001F9E0")

SEED = 20260704

st.title("EEG/QEEG Model-Readiness & Domain-Shift Dashboard")
st.caption(
    "Portfolio prototype by KONG Fung, Willson \u00b7 BSc Physics, CUHK \u00b7 "
    "built for the Brainmod Limited ML/AI Pipelines Intern application"
)
st.warning(
    "**Research/portfolio prototype -- synthetic data only.** This is not trained or "
    "validated on real clinical EEG, and no output here is a diagnostic claim. "
    "See `PROJECT_NOTE.md` for the real (non-synthetic) physics project this dashboard "
    "is adapted from, and its actual validation numbers and limitations.",
    icon="\u26A0\uFE0F",
)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1 \u00b7 Signal Pipeline",
    "2 \u00b7 Baseline Model & Domain Shift",
    "3 \u00b7 Data Dictionary & Model Card",
    "4 \u00b7 LLM/NLP Extraction",
    "5 \u00b7 About & Limitations",
])

# ---------------------------------------------------------------------------
with tab1:
    st.subheader("FFT-based EEG preprocessing \u2192 QEEG band-power features")
    col_a, col_b = st.columns([1, 2])
    with col_a:
        noise = st.slider("Montage noise level", 0.5, 3.0, 1.8, 0.1,
                           help="Higher = noisier headset/montage, e.g. a new pilot device")
        epoch_label = st.radio("Synthetic condition label", [0, 1], horizontal=True,
                                format_func=lambda v: "0 (baseline)" if v == 0 else "1 (elevated theta/beta)")
        seed_epoch = st.number_input("Epoch random seed", value=7, step=1)
        rng_epoch = np.random.default_rng(int(seed_epoch))
        raw = synth_epoch(rng_epoch, int(epoch_label), montage_noise=noise)
        clean, freqs, spec = bandpass_notch(raw, FS)
        rbp, _, psd = band_powers(clean, FS)
        st.caption(
            "Same math as the PHYS3061 Final Project's 3D-FFT phason-field "
            "reconstruction: a Fourier transform separates structure from "
            "stochastic noise, whether the signal is a scalp electrode "
            "voltage or a simulated order-parameter field."
        )

    with col_b:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=T_EPOCH, y=raw, name="Raw", line=dict(color="#9aa7b3", width=1)))
        fig.add_trace(go.Scatter(x=T_EPOCH, y=clean, name="FFT-filtered (0.5-45 Hz + 50 Hz notch)",
                                  line=dict(color="#1f77b4", width=2)))
        fig.update_layout(title="EEG epoch: raw vs. FFT-filtered", xaxis_title="Time (s)",
                           yaxis_title="Amplitude (a.u.)", height=350, margin=dict(t=40))
        st.plotly_chart(fig, use_container_width=True)

    fig2 = go.Figure(go.Bar(x=list(rbp.keys()), y=list(rbp.values()), marker_color="#2c7fb8"))
    fig2.update_layout(title="Relative QEEG band power (this epoch)", yaxis_title="Relative power",
                        height=320, margin=dict(t=40))
    st.plotly_chart(fig2, use_container_width=True)

# ---------------------------------------------------------------------------
with tab2:
    st.subheader("Interpretable baseline model, subject-wise split, domain-shift check")
    c1, c2, c3 = st.columns(3)
    with c1:
        n_pub = st.slider("Public-like subjects", 10, 80, 40, 5)
    with c2:
        n_pilot = st.slider("Pilot-like subjects", 5, 40, 10, 1)
    with c3:
        pilot_noise = st.slider("Pilot montage noise (\u00d7 public)", 1.0, 3.0, 1.8, 0.1)

    rng = np.random.default_rng(SEED)
    public_df = make_dataset(rng, n_pub, "public", montage_noise=1.0)
    pilot_df = make_dataset(rng, n_pilot, "brainmod_pilot", montage_noise=pilot_noise)

    train_mask, test_mask = subject_wise_split(public_df, rng)
    model = fit_baseline(public_df.loc[train_mask])
    acc_tr, auc_tr = evaluate(model, public_df.loc[train_mask])
    acc_te, auc_te = evaluate(model, public_df.loc[test_mask])
    acc_pi, auc_pi = evaluate(model, pilot_df)
    gap, verdict = domain_shift_report(auc_te, auc_pi)

    groups = ["Public (train)", "Public (held-out)", "Pilot-like (OOD)"]
    fig3 = go.Figure()
    fig3.add_trace(go.Bar(name="Accuracy", x=groups, y=[acc_tr, acc_te, acc_pi], marker_color="#1f77b4"))
    fig3.add_trace(go.Bar(name="ROC-AUC", x=groups, y=[auc_tr, auc_te, auc_pi], marker_color="#ff7f0e"))
    fig3.add_hline(y=0.5, line_dash="dash", line_color="gray")
    fig3.update_layout(barmode="group", height=380, yaxis_range=[0, 1.05],
                        title="In-domain vs. out-of-domain (domain-shift check)", margin=dict(t=40))
    st.plotly_chart(fig3, use_container_width=True)

    verdict_icon = "\U0001F534" if gap > 0.08 else "\U0001F7E2"
    st.metric("Domain-shift gap (held-out public \u2192 pilot-like), \u0394ROC-AUC", f"{gap:+.3f}")
    st.write(f"{verdict_icon} **Model-readiness verdict:** {verdict}")
    st.caption(
        "Subject-wise split enforced: epochs from the same subject never appear on both "
        "sides of train/test -- the standard EEG data-leakage guard the JD asks for."
    )

# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Pilot-data schema (data dictionary) + baseline model card")
    data_dict = build_data_dictionary()
    model_card = build_model_card(n_pub, acc_te, auc_te, acc_pi, auc_pi, gap, verdict)
    st.markdown("**Data dictionary**")
    st.dataframe(data_dict, use_container_width=True, hide_index=True)
    st.markdown("**Model card**")
    st.dataframe(model_card, use_container_width=True, hide_index=True)
    h = dataset_hash(pd.concat([public_df, pilot_df]))
    st.caption(f"Reproducibility: dataset version hash `{h}` \u00b7 seed `{SEED}` \u00b7 "
               f"{len(public_df)} public epochs \u00b7 {len(pilot_df)} pilot-like epochs")
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button("Download data dictionary (CSV)", data_dict.to_csv(index=False),
                            file_name="pilot_data_dictionary.csv")
    with dl2:
        st.download_button("Download model card (CSV)", model_card.to_csv(index=False),
                            file_name="model_card.csv")

# ---------------------------------------------------------------------------
with tab4:
    st.subheader("LLM/NLP-style structured extraction (research-prototype only)")
    st.caption(
        "Rule-based (regex/keyword + negation check) stand-in for an LLM extraction "
        "prompt. Try typing 'no dizziness' or 'denies headache' to see the negation guard."
    )
    note = st.text_area("Session note (free text)", value=EXAMPLE_NOTES[0], height=80)
    if note.strip():
        result = extract_structured(note)
        m1, m2, m3 = st.columns(3)
        m1.metric("Sleep (hours)", result["sleep_hours"] if result["sleep_hours"] is not None else "\u2014")
        m2.metric("Mood (/10)", result["mood_score_10"] if result["mood_score_10"] is not None else "\u2014")
        m3.metric("Adverse terms", result["adverse_terms_detected"])

    st.markdown("**Example notes**")
    st.dataframe(pd.DataFrame([{"note": n, **extract_structured(n)} for n in EXAMPLE_NOTES]),
                 use_container_width=True, hide_index=True)
    st.caption(
        "Negation-aware: 'no dizziness' / 'denies headache' / 'without tension' are "
        "correctly NOT flagged. Known limitation: misses double negation, distant "
        "negation, and sarcasm -- a deliberately simple heuristic, documented here "
        "rather than overclaimed."
    )

# ---------------------------------------------------------------------------
with tab5:
    st.subheader("About this dashboard & honest scope")
    st.markdown(
        """
This dashboard is a **portfolio prototype**, built to demonstrate the same skills the
Brainmod Limited *ML/AI Pipelines Intern -- EEG, QEEG & Clinical Data Systems* job
description asks for, using **synthetic data only**:

- **Signal processing / EEG pipeline** -- FFT bandpass + notch filtering, QEEG relative
  band-power extraction (Tab 1).
- **Baseline modeling & domain shift** -- interpretable logistic-regression baseline,
  enforced subject-wise train/test split, explicit in-domain vs. out-of-domain
  (public-like vs. pilot-like) evaluation (Tab 2).
- **Pilot-data schema & lightweight MLOps** -- data dictionary, model card, dataset
  version hash (Tab 3).
- **LLM/NLP human-language processing** -- structured extraction from free-text session
  notes, with a negation guard and an explicit research-only framing (Tab 4).

**What this is *not*:** trained or validated on real EEG/QEEG or clinical data; a
diagnostic tool; or a claim of hands-on EEG experience. My direct EEG experience is
zero, and I say so plainly -- this dashboard demonstrates *transfer* from a real,
independently validated physics project (3D-FFT phason-field reconstruction + SDE
solvers, PHYS3061 Final Project), documented honestly in **`PROJECT_NOTE.md`**
alongside this app, including that project's own real validation numbers and
limitations.

Built with Streamlit, NumPy, pandas, scikit-learn, and Plotly. See `README.md` for
how to run this locally and for links to the underlying coursework.
        """
    )
