
import networkx as nx
import pytest

from rumor_minimization.algorithms.baselines import select_bpm_edges


def make_graph():
    graph = nx.Graph()

    graph.add_edge("A", "B", weight=0.9)
    graph.add_edge("B", "C", weight=0.8)
    graph.add_edge("C", "D", weight=0.7)
    graph.add_edge("A", "D", weight=0.1)

    return graph


def test_bpm_returns_requested_number_of_edges():
    graph = make_graph()

    selected = select_bpm_edges(
        graph,
        budget=2,
        samples=1000,
        seed=42,
    )

    assert len(selected) == 2
    assert len(set(selected)) == 2


def test_bpm_does_not_modify_original_graph():
    graph = make_graph()
    original_edges = set(graph.edges())

    select_bpm_edges(
        graph,
        budget=2,
        samples=1000,
        seed=42,
    )

    assert set(graph.edges()) == original_edges


def test_bpm_is_reproducible():
    graph = make_graph()

    first = select_bpm_edges(
        graph, budget=2, samples=1000, seed=42
    )

    second = select_bpm_edges(
        graph, budget=2, samples=1000, seed=42
    )

    assert first == second


def test_bpm_rejects_invalid_budget():
    graph = make_graph()

    with pytest.raises(ValueError):
        select_bpm_edges(
            graph, budget=10, samples=100, seed=42
        )
