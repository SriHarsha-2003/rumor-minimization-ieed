
def calculate_containment_factor(
    original_spread: float,
    blocked_spread: float
) -> float:
    """Calculate Containment Factor using Equation (8)."""

    if original_spread < 0 or blocked_spread < 0:
        raise ValueError("Spread values cannot be negative.")

    if original_spread == 0:
        return 0.0

    return (
        (original_spread - blocked_spread)
        / original_spread
    ) * 100.0
