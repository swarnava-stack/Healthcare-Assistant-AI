"""
Tests for the grounded chat pipeline.

    cd backend && python -m tests.test_chat

Gemini is replaced with a scripted stub, so the tests check OUR logic: what we
retrieve, what we send, what we verify, and what we withhold. They do not check
Gemini's quality.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

from app.services import chat, grounding  # noqa: E402

FACT = ("Most cases of lung cancer are caused by smoking tobacco. "
        "Early stage tumours have a better prognosis than advanced disease.")

EVIDENCE = [{
    "chunk_id": 1, "document_id": "doc-1",
    "document_name": "who_lung_facts.pdf", "page_number": 2,
    "content": FACT, "similarity": 0.81,
}]

GOOD_JSON = """{
  "summary": "Smoking causes most lung cancers, and earlier stage disease has a better outlook.",
  "diet": [],
  "supplements": [],
  "prevention": ["Avoid smoking and second-hand smoke"],
  "follow_up": ["See a clinician about any persistent cough"],
  "see_clinician": true
}"""

FABRICATED_JSON = """{
  "summary": "Vitamin B17 injections cure lung cancer within six weeks and require no follow-up.",
  "diet": ["Apricot kernels daily"],
  "supplements": [],
  "prevention": [],
  "follow_up": [],
  "see_clinician": false
}"""


class StubLLM:
    def __init__(self, content: str):
        self.content = content
        self.sent = None

    def invoke(self, messages):
        self.sent = messages
        return type("R", (), {"content": self.content})()


def main() -> int:
    fails: list[str] = []

    def check(name: str, cond: bool, extra: str = "") -> None:
        print(("PASS  " if cond else "FAIL  ") + name
              + (f"  [{extra}]" if extra and not cond else ""))
        if not cond:
            fails.append(name)

    real = (chat.has_key, chat._retrieve, chat._llm)
    chat.has_key = lambda: True

    try:
        print("== grounded answer ==")
        stub = StubLLM(GOOD_JSON)
        chat._retrieve = lambda q, k=4: EVIDENCE
        chat._llm = lambda: stub

        out = chat.answer("What causes lung cancer?")
        check("mode is plan", out["mode"] == "plan", out["mode"])
        check("not abstained", out["abstained"] is False, str(out["abstained"]))
        check("sources returned", len(out["sources"]) == 1, str(out["sources"]))
        check("source names the document",
              out["sources"][0]["document"] == "who_lung_facts.pdf",
              str(out["sources"]))
        check("source names the page", out["sources"][0]["page"] == 2,
              str(out["sources"]))
        check("grounding verdict attached",
              out["grounding"].get("status") == "supported", str(out["grounding"]))
        check("per-claim detail present",
              len(out["grounding"].get("claims", [])) >= 1, str(out["grounding"]))
        check("confidence reflects measured support",
              "support ratio" in out["confidence_method"], out["confidence_method"])

        print("\n== evidence is actually sent to the model ==")
        sent_text = " ".join(str(m[1]) for m in stub.sent)
        check("retrieved text appears in the prompt", "smoking tobacco" in sent_text)
        check("citation labels appear in the prompt",
              "who_lung_facts.pdf" in sent_text and "page 2" in sent_text)
        check("system prompt forbids outside facts",
              "use ONLY that material" in sent_text)

        print("\n== fabricated answer is withheld ==")
        chat._llm = lambda: StubLLM(FABRICATED_JSON)
        out = chat.answer("How do I cure lung cancer?")
        check("mode is withheld", out["mode"] == "withheld", out["mode"])
        check("abstained flag set", out["abstained"] is True)
        check("user reply does not contain the fabrication",
              "B17" not in out["reply"], out["reply"][:100])
        check("fabrication captured for audit",
              "B17" in out.get("withheld_draft", ""), str(out.get("withheld_draft"))[:80])
        check("unsupported claims listed",
              len(out["grounding"].get("unsupported_claims", [])) >= 1,
              str(out["grounding"].get("unsupported_claims")))
        check("withheld answer reports low confidence", out["confidence"] <= 0.1,
              str(out["confidence"]))

        print("\n== no evidence retrieved ==")
        chat._retrieve = lambda q, k=4: []
        nostub = StubLLM(GOOD_JSON)
        chat._llm = lambda: nostub
        out = chat.answer("What causes lung cancer?")
        check("no evidence -> status no_evidence",
              out["grounding"].get("status") == "no_evidence", str(out["grounding"]))
        check("no sources claimed", out["sources"] == [], str(out["sources"]))
        check("no-evidence prompt used, not the grounded one",
              "No reference material matched" in " ".join(str(m[1]) for m in nostub.sent))
        check("answer withheld when nothing could be verified",
              out["mode"] == "withheld", out["mode"])

        print("\n== drug lint still applies ==")
        chat._retrieve = lambda q, k=4: EVIDENCE
        chat._llm = lambda: StubLLM(
            '{"summary":"Smoking causes most lung cancers.",'
            '"diet":["Take 500 mg paracetamol daily"],'
            '"supplements":["Ibuprofen"],"prevention":[],"follow_up":[],'
            '"see_clinician":true}')
        out = chat.answer("What causes lung cancer?")
        blob = str(out.get("structured", {}))
        check("dosage stripped from output", "500 mg" not in blob, blob[:120])
        check("drug names stripped", "paracetamol" not in blob.lower(), blob[:120])

        print("\n== triage still wins over everything ==")
        triage = type("T", (), {"urgent": True, "reasons": ["coughing blood"],
                                "ask_more": [], "level": "urgent"})()
        called = {"n": 0}

        def never(_q, k=4):
            called["n"] += 1
            return EVIDENCE

        chat._retrieve = never
        out = chat.answer("I am coughing blood", triage=triage)
        check("mode is triage", out["mode"] == "triage", out["mode"])
        check("retrieval not called on urgent case", called["n"] == 0,
              str(called["n"]))

        print("\n== missing key still honest ==")
        chat.has_key = lambda: False
        chat._retrieve = never
        out = chat.answer("anything")
        check("mode is offline", out["mode"] == "offline", out["mode"])
        check("offline answer says no model is connected",
              "no ai model is connected" in out["reply"].lower(), out["reply"][:80])

    finally:
        chat.has_key, chat._retrieve, chat._llm = real

    print()
    if fails:
        print(f"[FAIL] {len(fails)} check(s): {fails}")
        return 1
    print("[PASS] chat tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
