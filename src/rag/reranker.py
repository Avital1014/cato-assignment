"""
Post-retrieval reranker: recency weighting + source reliability scoring.

Applied after ChromaDB returns chunks, before agents consume them.

Recency weighting
-----------------
More recent calls carry more signal for an active negotiation.
A call from last week is more relevant than one from 8 months ago.
We decay the relevance score exponentially with age:
  recency_factor = exp(-lambda * days_old)
  lambda = 0.005  → half-life ~139 days (score halves every ~4.5 months)

Source reliability scoring
--------------------------
Not all sources are equally trustworthy:
  gong_summary  0.95  — structured, human-reviewed call summary
  gong_transcript 0.80 — raw transcript, may have transcription errors
  slack         0.70  — informal, unverified, single-person perspective
  pricing       0.90  — structured deal desk data
  policies      1.00  — authoritative internal policy document

Final score = cosine_similarity * recency_factor * reliability_weight

Why this matters
----------------
Without reranking, a 12-month-old transcript chunk with 0.91 cosine
similarity beats a last-week Slack message at 0.85 — even though the
Slack message is far more actionable for today's negotiation.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone

from ..state import EvidenceChunk


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_RELIABILITY: dict[str, float] = {
    "policies":   1.00,
    "pricing":    0.90,
    "gong":       0.88,   # summaries and transcripts share the same source_type
    "slack":      0.70,
    "salesforce": 0.85,
}

_DEFAULT_RELIABILITY = 0.75
_RECENCY_LAMBDA = 0.003   # exponential decay constant (~231-day half-life)
_REFERENCE_DATE = datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_date(date_str: str | None) -> datetime | None:
    if not date_str or date_str in ("unknown", "nan", "None", ""):
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S"):
        try:
            dt = datetime.strptime(date_str, fmt)
            return dt.replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _recency_factor(date_str: str | None) -> float:
    dt = _parse_date(date_str)
    if dt is None:
        return 0.85   # unknown date — moderate penalty, don't discard
    days_old = max(0, (_REFERENCE_DATE - dt).days)
    return math.exp(-_RECENCY_LAMBDA * days_old)


def _reliability(source_type: str) -> float:
    return _RELIABILITY.get(source_type, _DEFAULT_RELIABILITY)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def rerank(chunks: list[EvidenceChunk]) -> list[EvidenceChunk]:
    """
    Recompute each chunk's relevance_score as:
        final = cosine_sim * recency_factor * reliability_weight

    Returns the list sorted by final score descending.
    """
    reranked = []
    for chunk in chunks:
        date_str = chunk.metadata.get("call_date") or chunk.metadata.get("timestamp")
        rec = _recency_factor(date_str)
        rel = _reliability(chunk.source_type)
        final_score = round(chunk.relevance_score * rec * rel, 4)
        reranked.append(chunk.model_copy(update={
            "relevance_score": final_score,
            "metadata": {
                **chunk.metadata,
                "_recency_factor": round(rec, 4),
                "_reliability_weight": rel,
                "_original_cosine": chunk.relevance_score,
            },
        }))
    reranked.sort(key=lambda c: c.relevance_score, reverse=True)
    return reranked
