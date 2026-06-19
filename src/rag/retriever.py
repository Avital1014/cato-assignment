"""Permission-aware evidence retriever over ChromaDB."""
from __future__ import annotations

from ..state import EvidenceChunk, PermissionResult
from .indexer import _get_client, COLLECTION_NAME
from .reranker import rerank

_SENSITIVE_PRICING_LEVELS = {"sensitive_pricing"}
_RESTRICTED_LEVELS = {"restricted"}


def _access_level_allowed(
    access_level: str,
    permission: PermissionResult,
) -> bool:
    if access_level in _SENSITIVE_PRICING_LEVELS and not permission.can_view_sensitive_pricing:
        return False
    if access_level in _RESTRICTED_LEVELS and not permission.can_view_restricted_account:
        return False
    return True


def retrieve_evidence(
    permission: PermissionResult,
    query: str,
    n_results: int = 30,
) -> list[EvidenceChunk]:
    """Retrieve evidence chunks for an opportunity, filtered by user permissions."""
    if not permission.allowed:
        return []

    client = _get_client()
    collection = client.get_collection(COLLECTION_NAME)

    # Build where clause: match opportunity_id OR policy docs (ALL)
    opp_id = permission.opportunity_id
    where = {
        "$or": [
            {"opportunity_id": {"$eq": opp_id}},
            {"opportunity_id": {"$eq": "ALL"}},
        ]
    }

    results = collection.query(
        query_texts=[query],
        n_results=min(n_results, 200),
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    chunks: list[EvidenceChunk] = []
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for doc, meta, dist in zip(docs, metas, distances):
        source_type = meta.get("source_type", "")
        access_level = meta.get("source_access_level", "standard")

        # Enforce source type permission
        if source_type not in permission.allowed_source_types:
            continue

        # Enforce access level permission
        if not _access_level_allowed(access_level, permission):
            continue

        chunks.append(EvidenceChunk(
            chunk_id=meta.get("source_id", ""),
            source_type=source_type,
            source_file=meta.get("source_file", ""),
            source_id=meta.get("source_id", ""),
            opportunity_id=meta.get("opportunity_id", ""),
            text=doc,
            metadata=dict(meta),
            relevance_score=round(1 - float(dist), 4),
        ))

    # Rerank by recency + source reliability before returning
    chunks = rerank(chunks)

    return chunks
