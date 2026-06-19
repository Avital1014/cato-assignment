"""
Unit tests for permissions.py — deterministic, no LLM, no network.

All 4 demo scenarios + edge cases. Run from project root:
    pytest tests/test_permissions.py -v
"""
import os
import pytest
from pathlib import Path

# Point at real synthetic data
os.environ.setdefault("DATA_DIR", str(Path(__file__).parent.parent / "data" / "synthetic_data"))

# Clear LRU cache between tests so env changes take effect
import src.permissions as perm_module


@pytest.fixture(autouse=True)
def clear_cache():
    perm_module._load_permissions.cache_clear()
    perm_module._load_opportunities.cache_clear()
    perm_module._load_accounts.cache_clear()
    yield


# ---------------------------------------------------------------------------
# Demo scenario 1: standard authorized access
# ---------------------------------------------------------------------------

def test_opp1001_usr5001_allowed():
    """Maya Levin (account owner) can access OPP-1001."""
    result = perm_module.check_access("USR-5001", "OPP-1001")
    assert result.allowed is True
    assert result.user_id == "USR-5001"
    assert result.opportunity_id == "OPP-1001"


def test_opp1001_usr5001_source_types():
    """Maya has at least gong and salesforce in her allowed sources."""
    result = perm_module.check_access("USR-5001", "OPP-1001")
    assert "gong" in result.allowed_source_types
    assert "salesforce" in result.allowed_source_types


def test_opp1001_usr5001_no_approval_gates():
    """OPP-1001 is not a restricted opportunity — no approval gates expected."""
    result = perm_module.check_access("USR-5001", "OPP-1001")
    assert result.requires_approval_for == []


# ---------------------------------------------------------------------------
# Demo scenario 2: technical expansion
# ---------------------------------------------------------------------------

def test_opp1002_usr5002_allowed():
    """Owen Patel can access OPP-1002."""
    result = perm_module.check_access("USR-5002", "OPP-1002")
    assert result.allowed is True


# ---------------------------------------------------------------------------
# Demo scenario 3: restricted high-risk account
# ---------------------------------------------------------------------------

def test_opp1003_usr5003_allowed():
    """Nora Chen has restricted account access — should be allowed."""
    result = perm_module.check_access("USR-5003", "OPP-1003")
    assert result.allowed is True
    assert result.can_view_restricted_account is True


def test_opp1003_usr5003_approval_gates():
    """OPP-1003 is approval-required — gates should be populated."""
    result = perm_module.check_access("USR-5003", "OPP-1003")
    assert len(result.requires_approval_for) > 0
    assert "pricing" in result.requires_approval_for


def test_opp1003_usr5003_sensitive_pricing():
    """Nora Chen should be able to view sensitive pricing for OPP-1003."""
    result = perm_module.check_access("USR-5003", "OPP-1003")
    assert result.can_view_sensitive_pricing is True


# ---------------------------------------------------------------------------
# Demo scenario 4: unauthorized access — must be denied, zero leakage
# ---------------------------------------------------------------------------

def test_opp1003_usr5007_denied():
    """Harper Noor is not authorized for Eclipse (OPP-1003) — must be denied."""
    result = perm_module.check_access("USR-5007", "OPP-1003")
    assert result.allowed is False
    assert result.denial_reason is not None
    assert len(result.denial_reason) > 0


def test_opp1003_usr5007_no_source_types_leaked():
    """Denied result must not expose any allowed_source_types."""
    result = perm_module.check_access("USR-5007", "OPP-1003")
    assert result.allowed is False
    assert result.allowed_source_types == []


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_unknown_user_denied():
    result = perm_module.check_access("USR-9999", "OPP-1001")
    assert result.allowed is False
    assert "not found" in result.denial_reason.lower()


def test_unknown_opportunity_denied():
    result = perm_module.check_access("USR-5001", "OPP-9999")
    assert result.allowed is False
    assert "not found" in result.denial_reason.lower()


def test_wrong_account_denied():
    """USR-5002 (Meridian account) should not access OPP-1001 (Northstar account)."""
    result = perm_module.check_access("USR-5002", "OPP-1001")
    assert result.allowed is False
