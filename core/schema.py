"""Pilot-data schema (data dictionary) and model-card templates -- the
"lightweight MLOps: versioning, model cards, dataset notes" JD duty."""
from __future__ import annotations

import hashlib

import pandas as pd


def build_data_dictionary() -> pd.DataFrame:
    return pd.DataFrame([
        {"field": "session_id", "type": "string", "description": "Unique pilot session identifier"},
        {"field": "subject_id", "type": "string", "description": "Pseudonymous subject key (never split across train/test)"},
        {"field": "device_id / firmware_version", "type": "string", "description": "Headset serial + firmware build, for reproducibility"},
        {"field": "raw_eeg_fnirs", "type": "binary/array", "description": "Raw multi-channel EEG + fNIRS waveform"},
        {"field": "signal_quality_index", "type": "float", "description": "Impedance/contact-quality proxy per channel"},
        {"field": "rbp_delta..rbp_gamma", "type": "float [0,1]", "description": "Relative QEEG band power per epoch"},
        {"field": "qeeg_flag", "type": "bool", "description": "|z| > 2 vs normative reference -> clinician review"},
        {"field": "task_marker", "type": "categorical", "description": "Protocol/task event marker aligned to EEG timeline"},
        {"field": "questionnaire / symptom_scale", "type": "structured+free-text", "description": "Intake + session self-report, incl. adverse-event notes"},
        {"field": "label / outcome", "type": "categorical", "description": "Clinician-adjudicated outcome (never model-only)"},
    ])


def build_model_card(n_pub_subj: int, acc_te: float, auc_te: float,
                      acc_pi: float, auc_pi: float, gap: float, verdict: str) -> pd.DataFrame:
    return pd.DataFrame({
        "Field": ["Model", "Training data", "Validation method",
                  "Test accuracy (held-out public)", "Test ROC-AUC (held-out public)",
                  "OOD accuracy (pilot-like)", "OOD ROC-AUC (pilot-like)",
                  "Domain-shift gap (AUC)", "Intended use", "Out-of-scope use", "Known limitations"],
        "Value": ["Logistic regression on 5-band relative QEEG power",
                  f"{n_pub_subj} public-like subjects, subject-wise split",
                  "Subject-wise train/test split (no epoch leakage)",
                  f"{acc_te:.3f}", f"{auc_te:.3f}", f"{acc_pi:.3f}", f"{auc_pi:.3f}",
                  f"{gap:+.3f} ({verdict})",
                  "Research prototype for internal model-readiness review only",
                  "NOT for autonomous clinical diagnosis or unsupervised decision-making",
                  "Synthetic data; small pilot N; aggregate band-power features only; requires clinician sign-off"],
    })


def dataset_hash(df: pd.DataFrame) -> str:
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()[:16]
