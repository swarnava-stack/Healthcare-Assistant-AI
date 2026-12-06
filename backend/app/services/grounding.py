"""
Grounding verification — the "hallucination-aware" part, implemented for real.

What this does NOT do: detect lies, check medical correctness, or produce a
calibrated probability. What it DOES do: for each factual sentence in an answer,
measure whether the retrieved evidence actually supports it. A sentence with no
supporting evidence is flagged as unsupported.

Why not ask Gemini "is this hallucinated?": an LLM asked to grade its own output
is reliably overconfident, and there is no ground truth to check it against. Here
the reference is the retrieved text, which is inspectable.

Design notes:
  * Similarity is computed with TF-IDF cosine by default, so it runs offline and
    is deterministic. An embedding function can be injected for better recall.
  * Thresholds are deliberately conservative and documented, because a
    verification layer that flags everything is as useless as one that flags
    nothing.
  * Returns per-claim verdicts so the UI can show WHICH sentence is unsupported,
    not just a single opaque score.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Sequence

# Verdict thresholds. Calibrated by hand against the test set in
# backend/tests/test_grounding.py -- see that file for the measured numbers.
SUPPORTED_AT = 0.34      # strong overlap with one evidence chunk
PARTIAL_AT = 0.16        # weak overlap: some words shared, claim not established
MIN_CLAIM_WORDS = 3      # shorter fragments are headings, not claims

# A bullet that is a single noun phrase ("Vitamin C", "Rest") is a list item,
# not a claim. Require either a verb-ish token or a colon-free phrase of real
# length before treating a bullet as verifiable.
MIN_BULLET_WORDS = 4

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "than", "that", "this",
    "these", "those", "of", "in", "on", "at", "to", "for", "from", "by", "with",
    "as", "is", "are", "was", "were", "be", "been", "being", "it", "its", "their",
    "there", "which", "who", "whom", "what", "when", "where", "how", "why",
    "can", "could", "may", "might", "must", "should", "would", "will", "shall",
    "not", "no", "nor", "so", "such", "also", "very", "more", "most", "other",
    "into", "about", "after", "before", "during", "between", "you", "your",
    "we", "our", "they", "them", "he", "she", "his", "her", "i", "me", "my",
    "do", "does", "did", "have", "has", "had", "up", "out", "if", "because",
}

# Sentences that are advice or framing rather than verifiable claims.
NON_CLAIM_PATTERNS = [
    re.compile(r"^\s*(please|note|remember|consider|try|consult|see|contact|"
               r"speak|talk|ask|visit|call)\b", re.I),
    re.compile(r"^\s*(this|these|the following|below|above)\b.*\b(information|"
               r"guidance|advice|answer|response|list)\b", re.I),
    re.compile(r"\b(disclaimer|not medical advice|not a diagnosis)\b", re.I),
    re.compile(r"^\s*[-•*]\s*$"),
    # Imperative guidance ("Avoid smoking", "Drink water regularly") is an
    # instruction, not a factual assertion. Sources cannot "support" an
    # instruction, so scoring it produces false negatives and would push every
    # legitimate answer toward being withheld.
    re.compile(r"^\s*(avoid|eat|drink|keep|limit|reduce|increase|stop|quit|take|"
               r"wash|wear|seek|stay|get|contact|continue|use|check|monitor|rest|"
               r"exercise|sleep|maintain|ensure|make sure|aim|choose|prefer|"
               r"include|add|remove|book|schedule|arrange|share|tell)\b", re.I),
]


@dataclass
class ClaimVerdict:
    text: str
    score: float
    verdict: str          # supported | partial | unsupported
    best_chunk_index: int | None = None
    note: str = ""        # why a verdict was capped, for the UI


@dataclass
class GroundingResult:
    claims: list[ClaimVerdict] = field(default_factory=list)
    status: str = "unverified"     # supported | partial | unsupported | no_evidence
    supported_ratio: float = 0.0
    unsupported: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "supported_ratio": round(self.supported_ratio, 3),
            "claim_count": len(self.claims),
            "unsupported_claims": self.unsupported,
            "claims": [
                {"text": c.text, "score": round(c.score, 3),
                 "verdict": c.verdict, "evidence_chunk": c.best_chunk_index,
                 "note": c.note}
                for c in self.claims
            ],
        }


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = [w for w in words if w not in STOPWORDS and len(w) > 2]
    # light stemming: enough to match "tumour"/"tumours", "nodule"/"nodules"
    return [w[:-1] if len(w) > 4 and w.endswith("s") else w for w in out]


def split_claims(answer: str) -> list[str]:
    """
    Break an answer into sentence-level claims.

    Skips: headings, bullets shorter than MIN_CLAIM_WORDS tokens, advice
    sentences, and disclaimer text. We would rather verify 5 real claims than
    flag 12 headings as unsupported.
    """
    text = answer.strip()
    if not text:
        return []

    # protect common abbreviations before splitting on '.'
    text = re.sub(r"\b(Dr|Mr|Mrs|Ms|vs|e\.g|i\.e|approx|no)\.", r"\1<DOT>", text)
    raw = re.split(r"(?<=[.!?])\s+|\n{2,}|\n(?=[-•*])", text)

    claims: list[str] = []
    for piece in raw:
        orig = piece.strip()
        is_bullet = orig[:1] in {"-", "•", "*"}
        s = orig.strip(" -•*\t\n").replace("<DOT>", ".")
        if not s:
            continue
        if any(p.search(s) for p in NON_CLAIM_PATTERNS):
            continue
        toks = _tokens(s)
        # Short bullet items are list content ("Rest", "Vitamin C"), not claims.
        # Prose sentences of the same length are usually real claims, so the
        # threshold differs by context rather than being one blunt number.
        if is_bullet:
            if len(toks) < MIN_BULLET_WORDS:
                continue
        elif len(toks) < MIN_CLAIM_WORDS:
            continue
        claims.append(s)
    return claims


def _tfidf_vectors(docs: Sequence[str]) -> list[dict[str, float]]:
    tokenised = [_tokens(d) for d in docs]
    df: dict[str, int] = {}
    for toks in tokenised:
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    n = max(len(docs), 1)
    vectors: list[dict[str, float]] = []
    for toks in tokenised:
        tf: dict[str, float] = {}
        for t in toks:
            tf[t] = tf.get(t, 0.0) + 1.0
        vec = {}
        for t, f in tf.items():
            idf = math.log((1 + n) / (1 + df.get(t, 0))) + 1.0
            vec[t] = (1.0 + math.log(f)) * idf
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        vectors.append({t: v / norm for t, v in vec.items()})
    return vectors


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return float(sum(v * b.get(t, 0.0) for t, v in a.items()))


# Words that make a claim ASSERT more than the evidence does. If the answer says
# screening "is recommended" but the source only says it "is used", word overlap
# is high while the actual assertion is unsupported. Cosine similarity cannot see
# that difference, so it is checked explicitly.
ASSERTION_TERMS = (
    "recommend", "should", "must", "require", "cure", "treat", "prevent",
    "guarantee", "always", "never", "proven", "approved", "safe", "effective",
)
SPECIFICITY_TERMS = ("exactly", "precisely", "only", "all", "none", "definitely")

# Share of a claim's content words that must appear somewhere in the retrieved
# evidence. "Vitamin B17 injections cure lung cancer in six weeks" shares 'lung'
# and 'cancer' with a smoking paragraph, which is enough for cosine similarity
# but obviously not enough for support. Below this share, the claim is about
# something the documents do not discuss.
MIN_CONTENT_COVERAGE = 0.5


def _content_coverage(claim: str, evidence_texts: Sequence[str]) -> float:
    c_toks = set(_tokens(claim))
    if not c_toks:
        return 0.0
    e_toks: set[str] = set()
    for e in evidence_texts:
        e_toks.update(_tokens(e))
    return len(c_toks & e_toks) / len(c_toks)



def _cap_by_assertion(claim: str, evidence: str, label: str) -> tuple[str, str]:
    """
    Downgrade a high-similarity claim when it asserts more than the source does.

    Returns (label, note). Only ever downgrades, never upgrades: this is a guard
    against false confidence, so failing open would defeat its purpose.
    """
    c = claim.lower()
    e = evidence.lower()

    missing_assertions = [w for w in ASSERTION_TERMS if w in c and w not in e]
    if missing_assertions:
        return "partial", (
            "The source discusses this topic but does not make this "
            f"assertion ({missing_assertions[0]})."
        )

    missing_specific = [w for w in SPECIFICITY_TERMS if w in c and w not in e]
    if missing_specific:
        return "partial", (
            "The claim is more absolute than the source "
            f"({missing_specific[0]})."
        )

    # A number in the answer that appears nowhere in the source is the classic
    # fabricated statistic, regardless of how well the surrounding words match.
    c_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", c))
    e_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", e))
    if c_nums - e_nums and c_nums:
        return "partial", "A specific figure in the claim is not in the source."

    return label, ""


def verify(
    answer: str,
    evidence: Sequence[str],
    embed: Callable[[list[str]], list[list[float]]] | None = None,
) -> GroundingResult:
    """
    Verify an answer against retrieved evidence.

    embed: optional function mapping a list of strings to embedding vectors.
           If provided, cosine similarity is computed in embedding space, which
           catches paraphrase. If absent, TF-IDF is used (exact-word overlap).
    """
    claims = split_claims(answer)
    result = GroundingResult()

    clean_evidence = [e for e in (evidence or []) if e and e.strip()]
    if not claims:
        # Nothing verifiable was said. Two very different situations:
        #   no evidence at all -> we cannot vouch for the answer
        #   evidence exists but the answer is pure advice -> verification does
        #   not apply, and withholding would be wrong
        result.status = "no_evidence" if not clean_evidence else "not_applicable"
        return result
    if not clean_evidence:
        result.claims = [ClaimVerdict(c, 0.0, "unsupported", None) for c in claims]
        result.status = "no_evidence"
        result.supported_ratio = 0.0
        result.unsupported = claims
        return result

    import numpy as np

    if embed is not None:
        vecs = embed(list(claims) + list(clean_evidence))
        cv = np.asarray(vecs[: len(claims)], dtype=float)
        ev = np.asarray(vecs[len(claims):], dtype=float)
        cn = cv / (np.linalg.norm(cv, axis=1, keepdims=True) + 1e-9)
        en = ev / (np.linalg.norm(ev, axis=1, keepdims=True) + 1e-9)
        sims = cn @ en.T
        best_idx = sims.argmax(axis=1)
        best_scores = sims.max(axis=1)
    else:
        all_vecs = _tfidf_vectors(list(claims) + list(clean_evidence))
        cvec = all_vecs[: len(claims)]
        evec = all_vecs[len(claims):]
        best_idx, best_scores = [], []
        for cv in cvec:
            scores = [_cosine(cv, ev) for ev in evec]
            j = int(np.argmax(scores))
            best_idx.append(j)
            best_scores.append(float(scores[j]))

    verdicts: list[ClaimVerdict] = []
    for text, idx, score in zip(claims, best_idx, best_scores):
        if score >= SUPPORTED_AT:
            label = "supported"
        elif score >= PARTIAL_AT:
            label = "partial"
        else:
            label = "unsupported"

        note = ""
        coverage = _content_coverage(text, clean_evidence)
        if coverage < MIN_CONTENT_COVERAGE:
            # The sentence may share a topical word or two with the corpus, but
            # most of what it is about is not in the documents at all.
            label = "unsupported"
            note = f"Only {coverage:.0%} of this claim's terms appear in the sources."
        elif label == "supported":
            label, note = _cap_by_assertion(text, clean_evidence[int(idx)], label)

        verdicts.append(ClaimVerdict(text, float(score), label, int(idx), note))

    result.claims = verdicts
    n = len(verdicts)
    supported = sum(1 for v in verdicts if v.verdict == "supported")
    partial = sum(1 for v in verdicts if v.verdict == "partial")
    unsupported = [v.text for v in verdicts if v.verdict == "unsupported"]

    result.supported_ratio = supported / n if n else 0.0
    result.unsupported = unsupported

    if supported == n:
        result.status = "supported"
    elif supported + partial == n:
        # Every claim has SOME evidence behind it, but not all of it is fully
        # established. Calling that "supported" would overstate it.
        result.status = "partial"
    elif supported > 0:
        result.status = "partial"
    else:
        result.status = "unsupported"
    return result


def gate(result: GroundingResult, min_supported_ratio: float = 0.5) -> tuple[bool, str]:
    """
    Decide whether an answer may be shown as-is.

    Returns (allow, reason). Callers should qualify or withhold the answer when
    allow is False -- and say so, rather than silently dropping content.
    """
    if result.status == "not_applicable":
        # The answer contained no factual claims, only instructions. There is
        # nothing to ground, and nothing to withhold.
        return True, ""
    if result.status in {"no_evidence", "unsupported"}:
        return False, ("The retrieved documents do not support a confident answer "
                       "to this question.")
    if result.supported_ratio < min_supported_ratio:
        return False, ("Only part of this answer could be traced to the retrieved "
                       "documents. Treat it as a starting point, not a settled answer.")
    return True, ""
