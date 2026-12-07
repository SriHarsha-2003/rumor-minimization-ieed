
import networkx as nx
import numpy as np
import pytest

from rumor_minimization.algorithms.ieed import (
    calculate_node_influence,
    calculate_edge_blocking_efficiency,
    calculate_feature_matrix,
    normalize_features,
    calculate_entropy_weights,
    calculate_edge_criticalities,
    select_critical_edges,
)


def create_test_graph():
    """Create a small weighted network."""

    graph = nx.Graph()

    graph.add_edge("A", "B", weight=0.4)
    graph.add_edge("A", "C", weight=0.5)
    graph.add_edge("B", "C", weight=0.6)
    graph.add_edge("B", "D", weight=0.3)

    return graph


def test_node_influence():
    """Test node influence calculation."""

    graph = nx.Graph()

    graph.add_edge("A", "B", weight=0.5)
    graph.add_edge("A", "C", weight=0.5)

    influence = calculate_node_influence(graph)

    assert influence["A"] == pytest.approx(
        0.5 * np.log(2)
    )

    assert influence["B"] == 0.0
    assert influence["C"] == 0.0


def test_edge_blocking_efficiency():
    """Test Equation (2) with one common neighbour."""

    graph = nx.Graph()

    graph.add_edge("A", "B", weight=0.4)
    graph.add_edge("A", "C", weight=0.5)
    graph.add_edge("C", "B", weight=0.6)

    efficiency = calculate_edge_blocking_efficiency(
        graph, "A", "B"
    )

    expected = 0.4 * (1 - 0.5 * 0.6)

    assert efficiency == pytest.approx(expected)
    assert efficiency == pytest.approx(0.28)


def test_feature_matrix():
    """Test three-column edge feature construction."""

    graph = create_test_graph()

    edges, features = calculate_feature_matrix(graph)

    assert len(edges) == 4
    assert features.shape == (4, 3)
    assert np.all(features >= 0)


def test_feature_normalization():
    """Test Equation (4)."""

    matrix = np.array([
        [1.0, 2.0, 3.0],
        [3.0, 2.0, 1.0]
    ])

    normalized = normalize_features(matrix)

    expected = np.array([
        [0.25, 0.5, 0.75],
        [0.75, 0.5, 0.25]
    ])

    assert np.allclose(normalized, expected)
    assert np.allclose(normalized.sum(axis=0), 1.0)


def test_entropy_weights():
    """Test entropy weights sum to one."""

    matrix = np.array([
        [0.8, 0.2, 0.5],
        [0.2, 0.8, 0.5]
    ])

    weights = calculate_entropy_weights(matrix)

    assert len(weights) == 3
    assert np.all(weights >= 0)
    assert weights.sum() == pytest.approx(1.0)


def test_edge_criticalities():
    """Test edge criticality calculation."""

    graph = create_test_graph()

    criticalities = calculate_edge_criticalities(graph)

    assert len(criticalities) == graph.number_of_edges()

    assert all(
        value >= 0
        for value in criticalities.values()
    )


def test_ieed_selects_requested_budget():
    """Test iterative edge selection."""

    graph = create_test_graph()

    selected = select_critical_edges(graph, budget=2)

    assert len(selected) == 2
    assert len(set(selected)) == 2


def test_ieed_does_not_modify_original_graph():
    """Test preservation of the original network."""

    graph = create_test_graph()

    original_edges = set(graph.edges())

    select_critical_edges(graph, budget=2)

    assert set(graph.edges()) == original_edges


def test_ieed_zero_budget():
    """Test zero edge budget."""

    graph = create_test_graph()

    selected = select_critical_edges(graph, budget=0)

    assert selected == []


def test_ieed_rejects_invalid_budget():
    """Test invalid edge budget."""

    graph = create_test_graph()

    with pytest.raises(ValueError):
        select_critical_edges(graph, budget=100)


def test_ieed_rejects_negative_budget():
    """Test negative edge budget."""

    graph = create_test_graph()

    with pytest.raises(ValueError):
        select_critical_edges(graph, budget=-1)
