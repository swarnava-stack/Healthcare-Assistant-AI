"""
Triage rules. These run BEFORE Gemini, in plain Python.

Why: an LLM will happily give a diet plan to someone reporting breathlessness
at rest. This module says "stop, this needs a clinician today" and the chat
route returns that instead of a plan.

Rules live in YAML so they can be edited without touching code -- and so a
teacher can see the safety logic is not hidden inside a prompt.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import yaml

RULES = None


@dataclass
class TriageResult:
    urgent: bool
    level: str = "self_care"          # urgent | soon | self_care
    reasons: list[str] = field(default_factory=list)
    ask_more: list[str] = field(default_factory=list)


def load(path: str) -> None:
    global RULES
    with open(path, encoding="utf-8") as f:
        RULES = yaml.safe_load(f) or {}


def assess(age: int | None, symptoms: list[str], duration_days: int | None,
           temperature_c: float | None = None) -> TriageResult:
    if RULES is None:
        # fail safe: if rules did not load, do not give medical advice
        return TriageResult(True, "urgent", ["triage configuration unavailable"])

    text = " ".join(symptoms).lower()
    hit = [kw for kw in RULES.get("urgent_keywords", []) if kw in text]
    reasons = [f"reported: {k}" for k in hit]

    if temperature_c is not None and temperature_c >= RULES.get("fever_urgent_c", 39.5):
        reasons.append(f"temperature {temperature_c}C")
    if duration_days is not None and duration_days > RULES.get("max_self_care_days", 21):
        reasons.append(f"symptoms for {duration_days} days")

    if hit:
        return TriageResult(True, "urgent", reasons,
                            ["When did the breathlessness start?",
                             "Is it present at rest or only on exertion?"])

    if reasons:
        return TriageResult(True, "soon", reasons)

    # Missing information is not the same as "fine".
    ask = []
    if age is None:
        ask.append("How old are you?")
    if duration_days is None:
        ask.append("How many days have you had these symptoms?")
    if not symptoms:
        ask.append("What symptoms are you having?")
    return TriageResult(False, "self_care", [], ask)
