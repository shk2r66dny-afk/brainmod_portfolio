"""Regression tests for the two riskiest correctness properties in this
prototype: (1) subject-wise split must never leak a subject's epochs across
both sides of train/test, and (2) the negation guard in the NLP extractor
must not flag explicitly-denied symptoms."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.eeg_sim import make_dataset
from core.baseline_model import subject_wise_split
from core.nlp_extract import extract_structured


def test_subject_wise_split_has_no_overlap():
    rng = np.random.default_rng(42)
    df = make_dataset(rng, n_subj=20, tag="public", montage_noise=1.0, epochs_per_subj=4)
    train_mask, test_mask = subject_wise_split(df, rng, train_frac=0.75)

    train_subjects = set(df.loc[train_mask, "subject"])
    test_subjects = set(df.loc[test_mask, "subject"])

    assert train_subjects.isdisjoint(test_subjects)
    assert len(train_subjects) > 0
    assert len(test_subjects) > 0
    assert int(train_mask.sum()) + int(test_mask.sum()) == len(df)


def test_extract_structured_negation_guard():
    negated = extract_structured("Client reports no dizziness and denies headache.")
    assert negated["adverse_terms_detected"] == "none"

    flagged = extract_structured("Client reports headache and dizziness.")
    assert "headache" in flagged["adverse_terms_detected"]
    assert "dizziness" in flagged["adverse_terms_detected"]


if __name__ == "__main__":
    test_subject_wise_split_has_no_overlap()
    test_extract_structured_negation_guard()
    print("All tests passed.")
