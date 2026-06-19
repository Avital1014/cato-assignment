"""
Unit tests for rag/reranker.py — recency and reliability scoring.
"""
import pytest
from src.rag.reranker import rerank, _recency_factor, _reliability
from src.state import EvidenceChunk


def _chunk(source_id, source_type="gong", relevance=0.9, date=None):
    meta = {}
    if date:
        meta["call_date"] = date
    return EvidenceChunk(
        chunk_id=source_id, source_id=source_id, source_type=source_type,
        source_file="f", opportunity_id="OPP-1001",
        text="text", relevance_score=relevance, metadata=meta,
    )


# ---------------------------------------------------------------------------
# Recency factor
# ---------------------------------------------------------------------------

def test_today_gets_high_recency():
    from datetime import datetime, timezone
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    factor = _recency_factor(today)
    assert factor > 0.99   # nearly 1.0 for a call from today


def test_several_months_old_gets_lower_recency():
    factor = _recency_factor("2026-03-01")   # ~3-4 months old
    assert 0.7 < factor < 1.0   # mildly discounted


def test_very_old_call_heavily_discounted():
    factor = _recency_factor("2020-01-01")
    assert factor < 0.15


def test_unknown_date_gets_moderate_factor():
    factor = _recency_factor("unknown")
    assert factor == 0.85


def test_none_date_gets_moderate_factor():
    assert _recency_factor(None) == 0.85


# ---------------------------------------------------------------------------
# Reliability weights
# ---------------------------------------------------------------------------

def test_policy_highest_reliability():
    assert _reliability("policies") == 1.00


def test_slack_lower_than_gong():
    assert _reliability("slack") < _reliability("gong")


def test_unknown_source_gets_default():
    assert _reliability("unknown_source") == 0.75


# ---------------------------------------------------------------------------
# Reranking integration
# ---------------------------------------------------------------------------

def test_rerank_returns_sorted_descending():
    chunks = [
        _chunk("C1", source_type="slack",    relevance=0.9, date="2024-01-01"),
        _chunk("C2", source_type="policies", relevance=0.8, date="2025-12-01"),
        _chunk("C3", source_type="gong",     relevance=0.85, date="2025-11-01"),
    ]
    result = rerank(chunks)
    scores = [c.relevance_score for c in result]
    assert scores == sorted(scores, reverse=True)


def test_recent_high_reliability_beats_old_high_cosine():
    old_gong = _chunk("OLD", source_type="gong", relevance=0.95, date="2023-01-01")
    recent_policy = _chunk("NEW", source_type="policies", relevance=0.80, date="2025-12-01")
    result = rerank([old_gong, recent_policy])
    assert result[0].source_id == "NEW"   # recent policy beats old gong despite lower cosine


def test_rerank_stores_original_cosine_in_metadata():
    chunk = _chunk("C1", relevance=0.88, date="2025-06-01")
    result = rerank([chunk])
    assert result[0].metadata["_original_cosine"] == 0.88
    assert "_recency_factor" in result[0].metadata
    assert "_reliability_weight" in result[0].metadata


def test_rerank_empty_list():
    assert rerank([]) == []


def test_final_score_lower_than_original_for_old_chunk():
    old_chunk = _chunk("OLD", source_type="gong", relevance=0.9, date="2020-01-01")
    result = rerank([old_chunk])
    assert result[0].relevance_score < 0.9
