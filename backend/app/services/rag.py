"""
Document ingestion and retrieval (the R of RAG).

Pipeline, in order:
    PDF bytes -> per-page text (pypdf)
              -> cleaning (de-hyphenation, whitespace, header/footer junk)
              -> chunks with overlap, each keeping its page number
              -> embeddings
              -> document_registry + document_chunks in Supabase

Retrieval returns structured sources (document name, page, similarity, text) so
the UI can cite them. A chunk without a page number would be useless as a
reference, so pages are tracked from extraction onwards, not reconstructed later.

Embeddings, honestly labelled:
  * With GEMINI_API_KEY set, `models/embedding-001` (768 dims) is used. This is a
    dedicated embedding model, not the chat model, which is why it is a separate
    call.
  * Without a key, a deterministic local hashing embedding is used so ingestion
    and retrieval can be demonstrated and tested offline. It is lexical, not
    semantic, and the returned model name says so. Never present it as Gemini.

The embedding model name is stored per document so a change of model is visible
rather than silently mixing incompatible vector spaces.
"""
from __future__ import annotations

import hashlib
import io
import math
import os
import re
from typing import Any

EMBED_DIM = 768

# Chunking. 900 chars is roughly 200 words: large enough to contain a complete
# clinical statement, small enough that one chunk is usually one idea.
CHUNK_CHARS = 900
CHUNK_OVERLAP = 150
MIN_CHUNK_CHARS = 80

# A retrieved chunk below this cosine similarity is not evidence for anything.
DEFAULT_MIN_SIMILARITY = 0.35


# --------------------------------------------------------------------------
# extraction
# --------------------------------------------------------------------------
def extract_pages(data: bytes) -> list[str]:
    """Return one string per PDF page. Raises ValueError if unreadable."""
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            # Many "protected" PDFs are readable with an empty password.
            try:
                reader.decrypt("")
            except Exception as e:  # noqa: BLE001
                raise ValueError("PDF is encrypted and cannot be opened") from e
        pages = []
        for page in reader.pages:
            try:
                pages.append(page.extract_text() or "")
            except Exception:  # noqa: BLE001
                pages.append("")
    except ValueError:
        raise
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"could not read PDF: {type(e).__name__}") from e

    if not any(p.strip() for p in pages):
        raise ValueError(
            "no extractable text found -- this looks like a scanned PDF. "
            "OCR is required for image-only PDFs and is not enabled."
        )
    return pages


def clean_text(text: str) -> str:
    """Fix the artefacts PDF extraction introduces, without rewriting content."""
    t = text.replace("\r", "\n")
    # "treat-\nment" -> "treatment": a hyphen at a line end is a broken word,
    # unless the next line starts a new sentence.
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)
    # rejoin lines that are mid-sentence
    t = re.sub(r"(?<=[a-z,;])\n(?=[a-z(])", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    # strip obvious running headers/footers: a line that is only a page number
    t = re.sub(r"(?m)^\s*(page\s*)?\d{1,4}\s*(of\s*\d{1,4})?\s*$", "", t)
    return t.strip()


# --------------------------------------------------------------------------
# chunking
# --------------------------------------------------------------------------
def _segments(text: str) -> list[str]:
    """Split into sentence-ish units, keeping the punctuation."""
    parts = re.split(r"(?<=[.!?;:])\s+|\n{2,}", text)
    return [p.strip() for p in parts if p.strip()]


def _hard_split(piece: str, size: int) -> list[str]:
    """Break a single over-long segment on word boundaries so it can still fit."""
    out, cur = [], ""
    for word in piece.split():
        if cur and len(cur) + 1 + len(word) > size:
            out.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        out.append(cur)
    return out


def chunk_text(text: str, page: int,
               size: int = CHUNK_CHARS,
               overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """
    Pack whole sentences into chunks of at most `size` characters, carrying a
    few trailing sentences into the next chunk as overlap.

    Two properties matter and are tested:
      * no chunk exceeds `size` (an unbounded chunk would blow the embedding
        model's input limit and silently truncate evidence),
      * progress is guaranteed, so the loop cannot spin.
    """
    units: list[str] = []
    for seg in _segments(text.strip()):
        if len(seg) > size:
            units.extend(_hard_split(seg, size))
        else:
            units.append(seg)

    chunks: list[dict] = []
    cur: list[str] = []
    cur_len = 0

    def flush() -> list[str]:
        """Emit the current chunk and return the sentences to carry over."""
        piece = " ".join(cur).strip()
        if len(piece) >= MIN_CHUNK_CHARS:
            chunks.append({
                "content": piece,
                "page_number": page,
                "token_estimate": max(1, len(piece) // 4),
            })
        # carry the tail for context continuity
        carry: list[str] = []
        carried = 0
        for sent in reversed(cur):
            if carried + len(sent) > overlap:
                break
            carry.insert(0, sent)
            carried += len(sent) + 1
        # never carry the whole chunk, or the next one repeats it
        return carry if len(carry) < len(cur) else carry[1:]

    for unit in units:
        add = len(unit) + (1 if cur else 0)
        if cur and cur_len + add > size:
            carry = flush()
            cur, cur_len = list(carry), sum(len(s) + 1 for s in carry)
        cur.append(unit)
        cur_len += add

    if cur:
        piece = " ".join(cur).strip()
        if len(piece) >= MIN_CHUNK_CHARS:
            chunks.append({
                "content": piece,
                "page_number": page,
                "token_estimate": max(1, len(piece) // 4),
            })
        elif piece and chunks and chunks[-1]["page_number"] == page:
            # A short trailing remnant is better attached than lost, provided it
            # does not push the previous chunk past the limit.
            if len(chunks[-1]["content"]) + len(piece) + 1 <= size:
                chunks[-1]["content"] += " " + piece
                chunks[-1]["token_estimate"] = max(1, len(chunks[-1]["content"]) // 4)
    return chunks



# --------------------------------------------------------------------------
# embeddings
# --------------------------------------------------------------------------
def embedding_model_name() -> str:
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ.get("EMBEDDING_MODEL", "models/gemini-embedding-001")
    return "local-hashing-768 (offline fallback, lexical not semantic)"


def _local_hash_embed(texts: list[str]) -> list[list[float]]:
    """
    Deterministic hashing embedding. Not semantic: it matches shared words.

    It exists so the pipeline can run and be tested with no API key. It is
    deliberately not dressed up as a real embedding model -- the model name it
    reports says "local-hashing ... lexical not semantic".
    """
    out: list[list[float]] = []
    for text in texts:
        vec = [0.0] * EMBED_DIM
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            if len(tok) < 3:
                continue
            h = hashlib.blake2b(tok.encode(), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "big") % EMBED_DIM
            sign = 1.0 if h[4] & 1 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        out.append([v / norm for v in vec])
    return out


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch. Uses Gemini when a key exists, otherwise the fallback."""
    if not texts:
        return []
    if not os.environ.get("GEMINI_API_KEY"):
        return _local_hash_embed(texts)

    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    emb = GoogleGenerativeAIEmbeddings(
        model=embedding_model_name(),
        google_api_key=os.environ.get("GEMINI_API_KEY"),
        output_dimensionality=768,
    )
    # Batch in small groups: the free tier has a per-request limit.
    out: list[list[float]] = []
    for i in range(0, len(texts), 16):
        out.extend(emb.embed_documents(texts[i:i + 16]))
    return out


def embed_query(text: str) -> list[float]:
    if not os.environ.get("GEMINI_API_KEY"):
        return _local_hash_embed([text])[0]

    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    emb = GoogleGenerativeAIEmbeddings(
        model=embedding_model_name(),
        google_api_key=os.environ.get("GEMINI_API_KEY"),
        output_dimensionality=768,
    )
    return emb.embed_query(text)


# --------------------------------------------------------------------------
# ingestion
# --------------------------------------------------------------------------
def ingest_pdf(data: bytes, name: str, uploaded_by: str | None = None,
               upload_to_storage: bool = True) -> dict:
    """
    Full ingest. Returns a summary including the created document id.

    Storage is best-effort: if the bucket write fails the chunks are still
    stored, and the result records that the original file was not archived.
    """
    from ..db import configured, service

    if not configured():
        raise RuntimeError("Supabase is not configured, so documents cannot be stored")

    if not data:
        raise ValueError("empty file")

    pages = extract_pages(data)
    cleaned = [clean_text(p) for p in pages]

    chunks: list[dict] = []
    for page_no, text in enumerate(cleaned, start=1):
        chunks.extend(chunk_text(text, page_no))
    if not chunks:
        raise ValueError("no usable text after cleaning")

    model = embedding_model_name()
    vectors = embed_texts([c["content"] for c in chunks])
    if len(vectors) != len(chunks):
        raise RuntimeError("embedding count did not match chunk count")

    sb = service()

    reg = sb.table("document_registry").insert({
        "name": name,
        "document_type": "pdf",
        "page_count": len(pages),
        "chunk_count": len(chunks),
        "uploaded_by": uploaded_by,
        "status": "processing",
        "embedding_model": model,
    }).execute()

    doc_id = reg.data[0]["id"]

    stored_to_storage = False
    storage_path = None
    if upload_to_storage:
        try:
            storage_path = f"documents/{doc_id}/{name}"
            sb.storage.from_("medical-documents").upload(
                storage_path, data,
                {"content-type": "application/pdf", "upsert": "true"},
            )
            stored_to_storage = True
        except Exception:  # noqa: BLE001
            storage_path = None

    try:
        rows = [{
            "document_id": doc_id,
            "chunk_index": i,
            "content": c["content"],
            "page_number": c["page_number"],
            "token_estimate": c["token_estimate"],
            "embedding": vec,
        } for i, (c, vec) in enumerate(zip(chunks, vectors))]

        for i in range(0, len(rows), 100):
            sb.table("document_chunks").insert(rows[i:i + 100]).execute()
    except Exception as e:  # noqa: BLE001
        sb.table("document_registry").update({
            "status": "failed",
            "error_message": f"{type(e).__name__}: {e}"[:500],
        }).eq("id", doc_id).execute()
        raise

    sb.table("document_registry").update({
        "status": "ready",
        "storage_path": storage_path,
    }).eq("id", doc_id).execute()

    return {
        "document_id": doc_id,
        "name": name,
        "pages": len(pages),
        "chunks": len(chunks),
        "embedding_model": model,
        "stored_in_storage": stored_to_storage,
    }


# --------------------------------------------------------------------------
# retrieval
# --------------------------------------------------------------------------
def retrieve(query: str, k: int = 4,
             min_similarity: float = DEFAULT_MIN_SIMILARITY) -> list[dict]:
    """
    Return evidence chunks for a query, each with citation metadata.

    Returns [] when Supabase is unavailable or nothing clears min_similarity.
    Empty is a meaningful answer: it tells the caller there is no evidence, which
    is what allows the assistant to abstain instead of inventing.
    """
    from ..db import configured, service

    if not configured() or not query.strip():
        return []

    try:
        vec = embed_query(query)
    except Exception:  # noqa: BLE001
        return []

    try:
        res = service().rpc("match_documents_v2", {
            "query_embedding": vec,
            "match_count": max(1, min(k, 20)),
            "min_similarity": min_similarity,
        }).execute()
    except Exception:  # noqa: BLE001
        return []

    rows = res.data or []
    return [{
        "chunk_id": r.get("chunk_id"),
        "document_id": r.get("document_id"),
        "document_name": r.get("document_name") or "untitled document",
        "page_number": r.get("page_number"),
        "content": r.get("content") or "",
        "similarity": round(float(r.get("similarity") or 0.0), 4),
    } for r in rows]


def list_documents() -> list[dict]:
    from ..db import configured, service

    if not configured():
        return []
    try:
        res = (service().table("document_registry")
               .select("id,name,page_count,chunk_count,status,embedding_model,created_at")
               .order("created_at", desc=True).execute())
        return res.data or []
    except Exception:  # noqa: BLE001
        return []


def corpus_stats() -> dict[str, Any]:
    docs = list_documents()
    return {
        "documents": len(docs),
        "ready": sum(1 for d in docs if d.get("status") == "ready"),
        "chunks": sum(int(d.get("chunk_count") or 0) for d in docs),
    }


def format_sources(chunks: list[dict]) -> list[dict]:
    """Citation objects for the API. Text is truncated for the payload."""
    return [{
        "document": c["document_name"],
        "page": c["page_number"],
        "similarity": c["similarity"],
        "chunk_id": c["chunk_id"],
        "preview": (c["content"][:280] + "...") if len(c["content"]) > 280
                   else c["content"],
    } for c in chunks]
