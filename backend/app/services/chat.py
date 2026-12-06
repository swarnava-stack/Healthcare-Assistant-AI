
"""
Healthcare chatbot:
1. Emergency triage
2. Medical reference retrieval (RAG)
3. Gemini response generation
4. Response parsing and safety checks
5. Grounding verification and abstention

Two response paths:
- Grounded: factual medical answers must pass RAG grounding.
- General information: provides cautious educational and basic patient
  guidance when no references are available.

This is a medical information prototype, not a diagnostic system.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from . import grounding as grounding_mod
from . import rag


DISCLAIMER = (
    "General health information only. Not a diagnosis or a substitute "
    "for professional medical advice."
)


OUTPUT_SCHEMA = """
Return ONLY valid JSON using this exact structure:
{
  "summary": "A concise answer",
  "diet": [],
  "supplements": [],
  "prevention": [],
  "follow_up": [],
  "see_clinician": true
}
"""


GROUNDED_PROMPT = """You are a responsible healthcare information assistant.

Medical reference material has been provided.

Rules:
- Use ONLY the provided reference material for factual medical claims.
- Do not invent facts, statistics, causes, symptoms, or treatments.
- Do not diagnose medical conditions.
- Do not interpret a person's CT scan, X-ray, MRI, or laboratory results.
- Never prescribe medicines or recommend drug dosages.
- Never recommend specific medicines, drugs, brands, or supplements.
- If the reference material does not answer the question, say so.
- Use simple language and concise answers.
- Recommend professional medical care when appropriate.
- Give practical next steps when supported by the references.
- Distinguish general information from a medical diagnosis.

""" + OUTPUT_SCHEMA


GENERAL_INFO_PROMPT = """You are a responsible AI healthcare information
and patient guidance assistant.

IMPORTANT:
No matching medical reference documents were found in the application's
reference library. Your response is general medical information and is
NOT verified against that library.

YOUR PURPOSE:
Help patients understand common health problems and take reasonable,
low-risk steps while deciding whether professional medical care is needed.

You MUST try to provide a useful answer to every medical question.
Do not automatically refuse simply because a user describes personal
symptoms.

YOU MAY:
- Explain diseases, symptoms, medical terminology and common causes.
- Explain what common medical tests are used for.
- Provide general guidance for common, mild symptoms.
- Suggest appropriate low-risk self-care and comfort measures.
- Explain what symptoms the patient should monitor.
- Explain warning signs that require urgent medical attention.
- Help patients prepare useful information and questions for a doctor.
- Explain general prevention and healthy lifestyle measures.

PATIENT GUIDANCE RULES:
When a user describes symptoms:
1. Explain possible general causes without claiming a diagnosis.
2. Suggest reasonable, low-risk self-care when appropriate.
3. Explain what the patient should monitor.
4. Identify warning signs that require urgent attention.
5. Explain when routine medical assessment is advisable.
6. If essential information is missing, ask a short clarifying question.

MEDICAL SAFETY:
- Never claim that the patient definitely has or does not have a disease.
- Never prescribe medicines or recommend individual dosages.
- Never tell patients to start, stop or change prescribed treatment.
- Do not recommend supplements as treatment.
- Do not interpret personal CT scans, X-rays, MRIs or laboratory results
  as a diagnosis.
- Do not recommend delaying emergency care.
- Do not provide false reassurance.
- Do not invent statistics or claim certainty.
- For severe or potentially life-threatening symptoms, prioritize
  urgent medical assessment.
- Do not tell every patient to visit a doctor when reasonable general
  self-care and monitoring guidance is appropriate.
- If a question needs information you do not have, explain the limitation.

RESPONSE STYLE:
- Use simple language that ordinary patients can understand.
- Be practical, specific and empathetic.
- Explain what the patient can reasonably do next.
- Distinguish general information from personalized diagnosis.
- If uncertain, explain the uncertainty rather than inventing an answer.

STRUCTURED OUTPUT:
- summary: Main explanation and practical guidance.
- diet: Relevant general dietary guidance, only when appropriate.
- supplements: Always an empty array.
- prevention: Relevant preventive measures, only when appropriate.
- follow_up: Monitoring steps, warning signs, when to seek care,
  or a clarifying question.
- see_clinician: true when professional assessment is advisable.

Always disclose that the answer has not been verified against
the application's medical reference library.

""" + OUTPUT_SCHEMA


DRUG_PATTERNS = re.compile(
    r"\b(paracetamol|acetaminophen|ibuprofen|aspirin|"
    r"amoxicillin|azithromycin|prednisolone|prednisone|"
    r"codeine|morphine|salbutamol|albuterol)\b"
    r"|\b\d+(?:\.\d+)?\s*(?:mg|mcg|micrograms?|"
    r"milligrams?|ml|millilitres?|grams?)\b",
    re.IGNORECASE,
)


def has_key() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY"))


def _model_name() -> str:
    return os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")


def _llm():
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=_model_name(),
        google_api_key=os.environ.get("GEMINI_API_KEY"),
        response_mime_type="application/json",
    )


def _retrieve(question: str, k: int = 4) -> list[dict]:
    return rag.retrieve(question, k=k)


def _extract_text(raw: Any) -> str:
    """Extract text from string or LangChain content-block responses."""

    if isinstance(raw, str):
        return raw.strip()

    if isinstance(raw, list):
        parts = []

        for block in raw:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)

        return "\n".join(parts).strip()

    return str(raw).strip()


def _parse(raw: str) -> dict[str, Any] | None:
    """Parse and validate Gemini JSON output."""

    txt = raw.strip()

    if txt.startswith("```"):
        txt = re.sub(
            r"^```[a-zA-Z]*\s*|\s*```$",
            "",
            txt,
        ).strip()

    try:
        data = json.loads(txt)
    except (json.JSONDecodeError, TypeError):
        return None

    if not isinstance(data, dict):
        return None

    if "summary" not in data and isinstance(data.get("answer"), str):
        data["summary"] = data.pop("answer")

    data.setdefault("summary", "")
    data.setdefault("diet", [])
    data.setdefault("supplements", [])
    data.setdefault("prevention", [])
    data.setdefault("follow_up", [])
    data.setdefault("see_clinician", True)

    if not isinstance(data["summary"], str):
        return None

    for key in ("diet", "supplements", "prevention", "follow_up"):
        if not isinstance(data[key], list):
            return None

        if not all(isinstance(item, str) for item in data[key]):
            return None

    if not isinstance(data["see_clinician"], bool):
        return None

    return data


def _lint(text: str) -> list[str]:
    """Detect medicine and dosage references."""

    return sorted({
        match.group(0).lower()
        for match in DRUG_PATTERNS.finditer(text)
    })


def _reply_text(data: dict) -> str:
    parts = [data.get("summary", "")]

    for key, title in (
        ("diet", "Diet"),
        ("supplements", "Supplements"),
        ("prevention", "Prevention"),
        ("follow_up", "Follow-up"),
    ):
        items = data.get(key) or []

        if items:
            parts.append(
                f"{title}:\n" +
                "\n".join(f"- {item}" for item in items)
            )

    return "\n\n".join(part for part in parts if part)


def _format(
    data: dict,
    confidence: float,
    method: str,
    mode: str,
    sources: list[dict] | None = None,
    grounding: dict | None = None,
) -> dict:

    return {
        "mode": mode,
        "reply": _reply_text(data),
        "structured": data,
        "sources": sources or [],
        "grounding": grounding or {},
        "confidence": round(confidence, 2),
        "confidence_method": method,
        "abstained": False,
        "disclaimer": DISCLAIMER,
    }


def _abstain(message: str, mode: str = "withheld") -> dict:
    return {
        "mode": mode,
        "reply": message,
        "structured": {},
        "sources": [],
        "grounding": {},
        "confidence": 0.0,
        "confidence_method": "not assessed",
        "abstained": True,
        "disclaimer": DISCLAIMER,
    }


def _offline_plan() -> dict:
    data = {
        "summary": (
            "The healthcare AI service is currently unavailable. "
            "I cannot generate a reliable educational response right now."
        ),
        "diet": [],
        "supplements": [],
        "prevention": [],
        "follow_up": [
            "Please consult a qualified healthcare professional "
            "for personal medical advice."
        ],
        "see_clinician": True,
    }

    return _format(
        data,
        confidence=0.0,
        method="AI service unavailable",
        mode="offline",
    )


def _withheld(
    reason: str,
    draft: str,
    grounding: dict,
    sources: list[dict],
) -> dict:
    return {
        "mode": "withheld",
        "reply": (
            "I cannot provide a reliable answer from the medical "
            "reference material currently available. " + reason
        ),
        "structured": {},
        "sources": sources,
        "grounding": grounding,
        "withheld_draft": draft,
        "confidence": 0.0,
        "confidence_method": "grounding verification",
        "abstained": True,
        "disclaimer": DISCLAIMER,
    }


def answer(
    question: str,
    history: list[dict] | None = None,
    triage=None,
) -> dict:

    # 1. Emergency triage always takes priority.
    if triage is not None and triage.urgent:
        return {
            "mode": "triage",
            "reply": (
                "What you describe includes warning signs that need "
                "urgent medical attention. Please contact emergency "
                "services or seek urgent medical care now."
            ),
            "reasons": triage.reasons,
            "ask_more": triage.ask_more,
            "confidence": 0.95,
            "confidence_method": "rule-based triage",
            "abstained": True,
            "disclaimer": DISCLAIMER,
        }

    # 2. No Gemini API key.
    if not has_key():
        return _offline_plan()

    # 3. Retrieve medical reference material.
    t0 = time.perf_counter()

    try:
        evidence = _retrieve(question)
    except Exception as exc:
        print(f"[CHAT] Retrieval failed: {type(exc).__name__}")
        evidence = []

    print(
        f"[CHAT TIMING] Retrieval: "
        f"{time.perf_counter() - t0:.2f}s"
    )

    evidence_texts = [
        item["content"]
        for item in evidence
        if isinstance(item.get("content"), str)
    ]

    sources = rag.format_sources(evidence)

    # 4. Select the appropriate response path.
    has_evidence = bool(evidence_texts)

    prompt = GROUNDED_PROMPT if has_evidence else GENERAL_INFO_PROMPT

    try:
        messages = [("system", prompt)]

        for turn in (history or [])[-6:]:
            if not isinstance(turn, dict):
                continue

            role = "human" if turn.get("role") == "user" else "ai"

            messages.append((
                role,
                str(turn.get("content", ""))[:2000],
            ))

        if has_evidence:
            labelled = "\n\n".join(
                f"[{i + 1}] {item['document_name']}, "
                f"page {item['page_number']}:\n{item['content']}"
                for i, item in enumerate(evidence)
            )

            messages.append((
                "human",
                "Medical reference material:\n" + labelled[:6000],
            ))

        messages.append(("human", question))

        # 5. Generate response.
        t1 = time.perf_counter()

        response = _llm().invoke(messages)
        raw_text = _extract_text(response.content)

        print(
            f"[CHAT TIMING] Gemini: "
            f"{time.perf_counter() - t1:.2f}s"
        )

        data = _parse(raw_text)

    except Exception as exc:
        print(f"[CHAT] Gemini error: {type(exc).__name__}")

        return _abstain(
            "The healthcare AI service is temporarily unavailable. "
            "Please try again later or consult a qualified clinician.",
            mode="fallback",
        )

    # 6. Reject malformed responses.
    if data is None:
        return _abstain(
            "I could not produce a properly structured healthcare "
            "response. Please try again.",
            mode="invalid_json",
        )

    # 7. Safety checks.
    flagged = _lint(
        json.dumps(data, ensure_ascii=False)
    )

    if flagged:
        print("[CHAT] Response withheld by medicine safety filter.")

        return _abstain(
            "The generated response contained a medicine or dosage "
            "reference that this prototype does not provide. "
            "Please consult a qualified clinician.",
            mode="safety_block",
        )

    # Never allow supplement recommendations in this prototype.
    data["supplements"] = []

    drafted = _reply_text(data)

    # 8. General-information path.
    # No reference documents means no factual grounding is possible.
    # The response is explicitly labelled as unverified.
    if not has_evidence:
        data["summary"] = (
            "General educational information - not verified against "
            "the medical reference library.\n\n" + data["summary"]
        )

        return _format(
            data,
            confidence=0.0,
            method="not assessed; no reference documents available",
            mode="general_information",
            sources=[],
            grounding={
                "status": "no_evidence",
                "supported_ratio": 0.0,
            },
        )

    # 9. Grounded path: verification is mandatory.
    t2 = time.perf_counter()

    result = grounding_mod.verify(
        drafted,
        evidence_texts,
    )

    print(
        f"[CHAT TIMING] Grounding: "
        f"{time.perf_counter() - t2:.2f}s"
    )

    grounding = result.to_dict()

    allowed, reason = grounding_mod.gate(result)

    if not allowed:
        return _withheld(
            reason,
            drafted,
            grounding,
            sources,
        )

    # 10. Confidence estimate.
    score = 0.40 + 0.35 * result.supported_ratio

    if result.status == "partial":
        score -= 0.05

    if triage is not None and triage.level == "self_care":
        score += 0.05

    if data.get("see_clinician"):
        score += 0.05

    score = max(0.05, min(0.85, score))

    # 11. Determine grounded response mode.
    mode = (
        "plan"
        if result.status in ("not_applicable", "supported")
        else "plan_partial"
    )

    output = _format(
        data,
        confidence=score,
        method=(
            f"grounding support ratio "
            f"{result.supported_ratio:.2f} (not calibrated)"
        ),
        mode=mode,
        sources=sources,
        grounding=grounding,
    )

    if result.status == "partial":
        output["reply"] = (
            "Some information could not be verified against the "
            "available reference material. Treat it as unconfirmed.\n\n"
            + output["reply"]
        )

    return output
