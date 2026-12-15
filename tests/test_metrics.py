
import pytest

from rumor_minimization.metrics.containment import (
    calculate_containment_factor,
)


def test_containment_factor():
    """Test Equation (8)."""

    result = calculate_containment_factor(100, 65)

    assert result == pytest.approx(35.0)


def test_no_containment():
    """Test unchanged spread."""

    result = calculate_containment_factor(100, 100)

    assert result == pytest.approx(0.0)


def test_complete_containment():
    """Test complete rumour containment."""

    result = calculate_containment_factor(100, 0)

    assert result == pytest.approx(100.0)


def test_zero_original_spread():
    """Test zero original spread."""

    result = calculate_containment_factor(0, 0)

    assert result == 0.0


def test_negative_spread_rejected():
    """Test invalid spread values."""

    with pytest.raises(ValueError):
        calculate_containment_factor(-10, 5)


def test_negative_containment():
    """Test when blocking increases the observed spread."""

    result = calculate_containment_factor(100, 120)

    assert result == pytest.approx(-20.0)
