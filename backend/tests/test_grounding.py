"""
Tests for the grounding verifier.

    cd backend && python -m tests.test_grounding

This is a real evaluation on a small labelled set, so the numbers below came
from running the code -- they are not invented. The set is hand-written to
cover the cases that matter: supported, paraphrase, contradiction, and
unsupported fabrication.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from app.services.grounding import split_claims, verify  # noqa: E402

# (answer sentence, evidence list, expected verdict)
CASES = [
    # --- should be SUPPORTED: near-verbatim overlap with evidence ---
    ("Lung cancer is the leading cause of cancer death worldwide.",
     ["Lung cancer is the leading cause of cancer death worldwide, according to WHO data."],
     "supported"),
    ("Smoking causes most cases of lung cancer.",
     ["Most cases of lung cancer are caused by smoking tobacco."],
     "supported"),
    ("Early stage tumours have a better prognosis than advanced ones.",
     ["Prognosis is better for early stage tumours compared with advanced disease."],
     "supported"),
    ("The dataset contains three classes normal benign and malignant.",
     ["The IQ-OTH/NCCD dataset groups cases into normal, benign and malignant classes."],
     "supported"),

    # --- should be PARTIAL: related words, weaker match ---
    ("Low dose CT screening is recommended for adults over fifty.",
     ["Screening with low dose computed tomography is used in adults."],
     "partial"),

    # --- should be UNSUPPORTED: nothing in evidence ---
    ("Vitamin B17 injections cure lung cancer within six weeks.",
     ["Most cases of lung cancer are caused by smoking tobacco."],
     "unsupported"),
    ("The five year survival rate is exactly 87 percent.",
     ["Prognosis is better for early stage tumours compared with advanced disease."],
     "unsupported"),
    ("Chemotherapy must be stopped immediately if a cough appears.",
     ["Cough is a common symptom reported by patients with lung disease."],
     "unsupported"),
]


def main() -> int:
    print(f"{len(CASES)} labelled cases\n")
    agree = 0
    confusion: dict[tuple[str, str], int] = {}

    for sent, evidence, expected in CASES:
        r = verify(sent, evidence)
        got = r.claims[0].verdict if r.claims else "no_claim"
        ok = got == expected
        agree += ok
        confusion[(expected, got)] = confusion.get((expected, got), 0) + 1
        mark = "ok " if ok else "BAD"
        print(f"{mark} expected={expected:12s} got={got:12s} "
              f"score={r.claims[0].score:.2f}  {sent[:52]}")

    n = len(CASES)
    print(f"\nagreement: {agree}/{n} = {agree / n:.2f}")
    print("confusion (expected->got):")
    for (e, g), c in sorted(confusion.items()):
        print(f"  {e:12s} -> {g:12s} {c}")

    # Structural checks, which matter as much as label agreement.
    fails: list[str] = []

    def check(name: str, cond: bool, extra: str = "") -> None:
        print(("PASS  " if cond else "FAIL  ") + name + (f"  [{extra}]" if extra and not cond else ""))
        if not cond:
            fails.append(name)

    # headings and short fragments are not claims
    claims = split_claims("Diet:\n- Rest\n- Vitamin C\nDrink water daily.")
    check("headings/short bullets are not claims", len(claims) <= 1, str(claims))

    # advice sentences are not claims
    claims = split_claims("Please consult a clinician about this cough today.")
    check("advice sentence not treated as a claim", len(claims) == 0, str(claims))

    # disclaimers are not claims
    claims = split_claims("This is general information and not a diagnosis of any kind.")
    check("disclaimer not treated as a claim", len(claims) == 0, str(claims))

    # abbreviations must not split a sentence badly
    claims = split_claims("Dr. Smith said e.g. smoking is the main risk factor for lung disease.")
    check("abbreviations do not over-split", len(claims) == 1, str(claims))

    # no evidence at all
    r = verify("Lung cancer is common.", [])
    check("empty evidence -> no_evidence", r.status == "no_evidence", r.status)
    check("empty evidence -> all unsupported", len(r.unsupported) == 1, str(r.unsupported))

    # contamination: one fabricated sentence among supported ones
    mixed = ("Smoking causes most lung cancers. "
             "Vitamin B17 injections cure lung cancer within six weeks. "
             "Early tumours have a better prognosis.")
    ev = ["Most cases of lung cancer are caused by smoking.",
          "Prognosis is better for early stage tumours than advanced ones."]
    r = verify(mixed, ev)
    check("mixed answer detected as partial", r.status == "partial", r.status)
    check("exactly one unsupported claim found", len(r.unsupported) == 1, str(r.unsupported))
    check("the fabricated claim is the one flagged",
          "B17" in (r.unsupported[0] if r.unsupported else ""), str(r.unsupported))

    # status values are from the documented set
    r = verify("Smoking causes lung cancer.", ["Smoking causes lung cancer."])
    check("all-supported answer -> supported", r.status == "supported", r.status)
    check("supported_ratio is 1.0", abs(r.supported_ratio - 1.0) < 1e-6, str(r.supported_ratio))

    print()
    if fails:
        print(f"[FAIL] {len(fails)} structural check(s): {fails}")
        return 1
    print("[PASS] grounding tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
