
import networkx as nx
import pytest

from rumor_minimization.diffusion.ic_model import run_ic
from rumor_minimization.diffusion.simulation import (
    estimate_spread,
    select_random_sources,
)


def test_ic_activates_all_nodes_with_probability_one():
    """Test guaranteed propagation."""

    graph = nx.Graph()
    graph.add_edge("A", "B", weight=1.0)
    graph.add_edge("B", "C", weight=1.0)

    active = run_ic(graph, {"A"}, seed=42)

    assert active == {"A", "B", "C"}


def test_ic_stops_when_probability_is_zero():
    """Test that zero-probability edges do not propagate."""

    graph = nx.Graph()
    graph.add_edge("A", "B", weight=0.0)
    graph.add_edge("B", "C", weight=0.0)

    active = run_ic(graph, {"A"}, seed=42)

    assert active == {"A"}


def test_ic_rejects_invalid_sources():
    """Test source validation."""

    graph = nx.Graph()
    graph.add_edge("A", "B", weight=1.0)

    with pytest.raises(ValueError):
        run_ic(graph, {"X"}, seed=42)


def test_monte_carlo_spread():
    """Test mean spread with guaranteed propagation."""

    graph = nx.Graph()
    graph.add_edge("A", "B", weight=1.0)
    graph.add_edge("B", "C", weight=1.0)

    spread = estimate_spread(
        graph,
        {"A"},
        repetitions=5,
        seed=42
    )

    assert spread == 3.0


def test_monte_carlo_reproducibility():
    """Test repeatability with the same seed."""

    graph = nx.Graph()
    graph.add_edge("A", "B", weight=0.5)
    graph.add_edge("B", "C", weight=0.5)

    first = estimate_spread(
        graph,
        {"A"},
        repetitions=100,
        seed=42
    )

    second = estimate_spread(
        graph,
        {"A"},
        repetitions=100,
        seed=42
    )

    assert first == second


def test_random_source_selection():
    """Test reproducible source selection."""

    graph = nx.path_graph(["A", "B", "C", "D", "E"])

    first = select_random_sources(
        graph,
        source_fraction=0.4,
        seed=42
    )

    second = select_random_sources(
        graph,
        source_fraction=0.4,
        seed=42
    )

    assert len(first) == 2
    assert first == second
    assert first.issubset(graph.nodes)


def test_invalid_repetitions():
    """Test Monte Carlo repetition validation."""

    graph = nx.Graph()
    graph.add_edge("A", "B", weight=1.0)

    with pytest.raises(ValueError):
        estimate_spread(graph, {"A"}, repetitions=0)
