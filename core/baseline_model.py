"""Interpretable baseline QEEG classifier with subject-wise validation and an
explicit in-domain vs. out-of-domain (domain-shift) evaluation.

Rehearses two JD duties directly: (1) "build simple interpretable baselines
before attempting more complex deep learning models", and (2) "evaluate
whether provisional models trained on public datasets transfer to
Brainmod-like data or require retraining/reframing".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

from core.eeg_sim import BAND_NAMES

FEATURE_COLS = [f"rbp_{k}" for k in BAND_NAMES]


def subject_wise_split(df: pd.DataFrame, rng: np.random.Generator, train_frac: float = 0.75):
    """Split subjects (never epochs) into train/test so that no subject's
    epochs appear on both sides -- the standard EEG data-leakage guard:
    correlated epochs from one subject must not leak across the split."""
    subjects = np.asarray(df["subject"].unique(), dtype=object)
    rng.shuffle(subjects)
    cut = max(1, int(train_frac * len(subjects)))
    train_subj, test_subj = set(subjects[:cut]), set(subjects[cut:])
    train_mask = df["subject"].isin(train_subj)
    test_mask = df["subject"].isin(test_subj)
    return train_mask, test_mask


def fit_baseline(df_train: pd.DataFrame) -> LogisticRegression:
    """Simple, interpretable baseline -- logistic regression on relative
    QEEG band powers -- deliberately chosen before any deep-learning model."""
    model = LogisticRegression(max_iter=1000)
    model.fit(df_train[FEATURE_COLS], df_train["label"])
    return model


def evaluate(model: LogisticRegression, df_eval: pd.DataFrame):
    proba = model.predict_proba(df_eval[FEATURE_COLS])[:, 1]
    pred = (proba >= 0.5).astype(int)
    acc = accuracy_score(df_eval["label"], pred)
    try:
        auc = roc_auc_score(df_eval["label"], proba)
    except ValueError:
        auc = float("nan")
    return acc, auc


def domain_shift_report(auc_held_out: float, auc_ood: float, gap_threshold: float = 0.08):
    """A large ROC-AUC drop between held-out in-domain and out-of-domain
    evaluation signals domain shift -- the model likely needs retraining or
    reframing on the new (pilot-like) data rather than being deployed as-is."""
    gap = auc_held_out - auc_ood
    verdict = ("RETRAIN / REFRAME on pilot data" if gap > gap_threshold
               else "provisionally transferable, monitor closely")
    return gap, verdict
