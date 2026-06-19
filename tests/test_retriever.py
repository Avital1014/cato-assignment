"""
Unit tests for the RAG retriever — permission filtering logic.

These tests use a mocked ChromaDB collection so they run without a built index.
Run from project root:
    pytest tests/test_retriever.py -v
"""
import os
import pytest
from unittest.mock import MagicMock, patch
from pathlib import Path

os.environ.setdefault("DATA_DIR", str(Path(__file__).parent.parent / "data" / "synthetic_data"))

from src.state import PermissionResult, EvidenceChunk

# The retriever calls _get_client() (imported from indexer), then client.get_collection().
_PATCH_TARGET = "src.rag.retriever._get_client"


def _make_permission(
    user_id="USR-5001",
    opp_id="OPP-1001",
    allowed_source_types=None,
    can_view_sensitive_pricing=False,
    can_view_restricted_account=False,
) -> PermissionResult:
    return PermissionResult(
        user_id=user_id,
        user_name="Test User",
        role="ae",
        opportunity_id=opp_id,
        allowed=True,
        allowed_source_types=allowed_source_types or ["gong", "salesforce", "slack", "policy"],
        can_view_sensitive_pricing=can_view_sensitive_pricing,
        can_view_restricted_account=can_view_restricted_account,
    )


def _wire_mock(mock_get_client, docs, metadatas, distances):
    """Set up the mock chain: _get_client() → client → collection → query result."""
    mock_col = MagicMock()
    mock_get_client.return_value.get_collection.return_value = mock_col
    mock_col.query.return_value = {
        "documents": [docs],
        "metadatas": [metadatas],
        "distances": [distances],
        "ids": [[f"id-{i}" for i in range(len(docs))]],
    }
    return mock_col
    return mock_col


@patch(_PATCH_TARGET)
def test_filters_by_source_type(mock_get_client):
    """Only chunks whose source_type is in allowed_source_types are returned."""
    from src.rag import retriever

    _wire_mock(mock_get_client,
        docs=["gong text", "pricing text", "slack text"],
        metadatas=[
            {"source_id": "S1", "source_type": "gong",    "source_file": "f1", "opportunity_id": "OPP-1001", "source_access_level": "standard"},
            {"source_id": "S2", "source_type": "pricing", "source_file": "f2", "opportunity_id": "OPP-1001", "source_access_level": "sensitive_pricing"},
            {"source_id": "S3", "source_type": "slack",   "source_file": "f3", "opportunity_id": "OPP-1001", "source_access_level": "standard"},
        ],
        distances=[0.1, 0.2, 0.3],
    )

    perm = _make_permission(allowed_source_types=["gong"])
    chunks = retriever.retrieve_evidence(perm, "test query")

    source_types = {c.source_type for c in chunks}
    assert "gong" in source_types
    assert "pricing" not in source_types
    assert "slack" not in source_types


@patch(_PATCH_TARGET)
def test_sensitive_pricing_gated(mock_get_client):
    """Pricing chunks are hidden unless user has can_view_sensitive_pricing."""
    from src.rag import retriever

    _wire_mock(mock_get_client,
        docs=["gong text", "pricing text"],
        metadatas=[
            {"source_id": "S1", "source_type": "gong",    "source_file": "f1", "opportunity_id": "OPP-1001", "source_access_level": "standard"},
            {"source_id": "S2", "source_type": "pricing", "source_file": "f2", "opportunity_id": "OPP-1001", "source_access_level": "sensitive_pricing"},
        ],
        distances=[0.1, 0.2],
    )

    perm_no = _make_permission(allowed_source_types=["gong", "pricing"], can_view_sensitive_pricing=False)
    chunks_no = retriever.retrieve_evidence(perm_no, "test")
    assert all(c.source_type != "pricing" for c in chunks_no)

    perm_yes = _make_permission(allowed_source_types=["gong", "pricing"], can_view_sensitive_pricing=True)
    chunks_yes = retriever.retrieve_evidence(perm_yes, "test")
    assert any(c.source_type == "pricing" for c in chunks_yes)


@patch(_PATCH_TARGET)
def test_opportunity_isolation(mock_get_client):
    """
    Opportunity isolation is enforced by the ChromaDB where clause (not by Python post-filtering).
    The retriever passes a $or filter to ChromaDB — this test verifies that the correct
    where clause is sent, and that ALL-scoped docs (policy) pass through alongside opp-specific ones.
    """
    from src.rag import retriever

    mock_col = _wire_mock(mock_get_client,
        docs=["correct opp", "policy text"],
        metadatas=[
            {"source_id": "S1", "source_type": "gong",   "source_file": "f1", "opportunity_id": "OPP-1001", "source_access_level": "standard"},
            {"source_id": "S3", "source_type": "policy", "source_file": "f3", "opportunity_id": "ALL",      "source_access_level": "standard"},
        ],
        distances=[0.1, 0.3],
    )

    perm = _make_permission(opp_id="OPP-1001", allowed_source_types=["gong", "policy"])
    chunks = retriever.retrieve_evidence(perm, "test")

    # Both chunks come through (ChromaDB already filtered — that's trusted)
    ids = {c.source_id for c in chunks}
    assert "S1" in ids
    assert "S3" in ids

    # Verify the where clause sent to ChromaDB includes both opp-specific and ALL conditions
    call_kwargs = mock_col.query.call_args.kwargs
    where = call_kwargs.get("where", {})
    or_clauses = where.get("$or", [])
    opp_ids_in_clause = [
        list(c.values())[0].get("$eq") for c in or_clauses if "opportunity_id" in c
    ]
    assert "OPP-1001" in opp_ids_in_clause
    assert "ALL" in opp_ids_in_clause


@patch(_PATCH_TARGET)
def test_denied_permission_returns_empty(mock_get_client):
    """If permission.allowed is False, retriever returns [] without touching ChromaDB."""
    from src.rag import retriever

    perm = PermissionResult(
        user_id="USR-9999", user_name="X", role="unknown",
        opportunity_id="OPP-1001", allowed=False,
        denial_reason="test denial",
    )
    chunks = retriever.retrieve_evidence(perm, "test")
    assert chunks == []
    mock_get_client.assert_not_called()
