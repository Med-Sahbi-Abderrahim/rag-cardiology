import threading
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from config import settings


# Lazy-loaded shared embedding model (read-only inference across sessions)
_model: Optional[SentenceTransformer] = None
_model_lock = threading.Lock()
_encode_lock = threading.Lock()


def get_model() -> SentenceTransformer:
    """Lazily load and return the shared SentenceTransformer model."""
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                _model = SentenceTransformer(settings.embedding_model)
    return _model


def _encode_texts(texts: List[str]) -> np.ndarray:
    """Thread-safe embedding generation returning L2-normalized float32 vectors."""
    embedder = get_model()
    with _encode_lock:
        embeddings = embedder.encode(texts, show_progress_bar=False)
    vectors = np.array(embeddings, dtype="float32")
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    faiss.normalize_L2(vectors)
    return vectors


def create_faiss_index(
    chunks: List[Dict],
    document_name: Optional[str] = None,
) -> Tuple[faiss.Index, List[Dict]]:
    """Create a session-scoped FAISS cosine-similarity index and chunk store."""
    if not chunks:
        raise ValueError("Cannot create index from empty chunks.")

    stored_chunks: List[Dict] = []
    for chunk in chunks:
        item = dict(chunk)
        if document_name and "document" not in item:
            item["document"] = document_name
        stored_chunks.append(item)

    texts = [chunk["text"] for chunk in stored_chunks]
    embeddings = _encode_texts(texts)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    return index, stored_chunks


def search_context(
    queries: List[str],
    index: Optional[faiss.Index],
    chunks: List[Dict],
    k: Optional[int] = None,
    similarity_threshold: Optional[float] = None,
    document_name: Optional[str] = None,
) -> Tuple[List[Dict], List[Dict]]:
    """Retrieve top-k relevant chunks using cosine similarity across multiple queries."""
    if index is None or index.ntotal == 0 or not chunks:
        return [], []

    top_k = min(k or settings.retrieval_top_k, index.ntotal)
    threshold = (
        settings.similarity_threshold
        if similarity_threshold is None
        else similarity_threshold
    )

    clean_queries = [q.strip() for q in queries if q and q.strip()]
    if not clean_queries:
        return [], []

    merged_results: Dict[int, float] = {}
    query_vectors = _encode_texts(clean_queries)

    for q_idx in range(len(clean_queries)):
        query_vector = query_vectors[q_idx : q_idx + 1]
        scores, indices = index.search(query_vector, top_k)

        for idx, score in zip(indices[0], scores[0]):
            if idx < 0 or idx >= len(chunks):
                continue
            float_score = float(score)
            if float_score < threshold:
                continue
            if idx not in merged_results or float_score > merged_results[idx]:
                merged_results[idx] = float_score

    final = sorted(merged_results.items(), key=lambda x: x[1], reverse=True)

    results: List[Dict] = []
    sources: List[Dict] = []
    for idx, score in final:
        chunk = chunks[idx]
        page = chunk.get("page")
        reliable_page = page if isinstance(page, int) and page > 0 else None
        rounded_score = round(score, 3) if 0.0 <= score <= 1.0 else None
        doc_name = chunk.get("document") or document_name or "Document"

        results.append(
            {
                "text": chunk["text"],
                "page": reliable_page,
                "score": rounded_score,
            }
        )
        source_entry: Dict = {
            "document": doc_name,
            "text": chunk["text"],
        }
        if reliable_page is not None:
            source_entry["page"] = reliable_page
        if rounded_score is not None:
            source_entry["score"] = rounded_score
        sources.append(source_entry)

    return results, sources
