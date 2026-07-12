"""Lightweight rule-based structured extraction (regex/keyword) -- a
dependency-free stand-in for an LLM/NLP extraction prototype over free-text
questionnaire / session-note data.

In production this JD duty would call an LLM with a constrained schema;
outputs must stay research/prototype-only, never autonomous diagnosis.
Includes a small negation check (e.g. "no dizziness") -- a deliberately
simple heuristic, itself a documented limitation vs. a real NLP/LLM approach
(it will miss double negation, distant negation, and sarcasm).
"""

from __future__ import annotations

import re

ADVERSE_KEYWORDS = ["headache", "dizziness", "irritability", "brain fog", "tension"]
NEGATION_TERMS = ("no ", "not ", "denies", "without")


def extract_structured(note: str) -> dict:
    sleep = re.search(r"(\d+(?:\.\d+)?)\s*h(?:ours)?", note)
    mood = re.search(r"mood\s*(\d+)\s*/\s*10", note)
    note_l = note.lower()
    flags = []
    for kw in ADVERSE_KEYWORDS:
        idx = note_l.find(kw)
        if idx == -1:
            continue
        clause_start = (
            max(note_l.rfind(sep, 0, idx) + 1 for sep in (";", "."))
            if any(sep in note_l[:idx] for sep in (";", "."))
            else 0
        )
        window = note_l[clause_start:idx]
        if not any(neg in window for neg in NEGATION_TERMS):
            flags.append(kw)
    return {
        "sleep_hours": float(sleep.group(1)) if sleep else None,
        "mood_score_10": int(mood.group(1)) if mood else None,
        "adverse_terms_detected": ", ".join(flags) if flags else "none",
        "note_source": "research_prototype_only",
    }


EXAMPLE_NOTES = [
    "Client reports 5.5 hours sleep, mood 6/10, mild headache after session, no dizziness.",
    "Sleep 7h, mood 8/10, felt calm and focused, slight neck tension from headset strap.",
    "Only 4 hours sleep last night, mood 3/10, reports brain fog and irritability.",
    "Sleep 6.5h, mood 7/10, no adverse effects, requests longer session next time.",
    "Client denies headache and dizziness; mood 9/10 after 8h sleep.",
]
