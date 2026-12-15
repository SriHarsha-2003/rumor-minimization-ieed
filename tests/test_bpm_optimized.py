import networkx as nx
import numpy as np
import pytest

from rumor_minimization.algorithms.baselines import (
    select_bpm_edges,
)

def graph_fixture():
    g = nx.Graph()
    g.add_weighted_edges_from([
        ("A", "B", 0.25),
        ("B", "C", 0.45),
        ("C", "D", 0.65),
        ("A", "D", 0.15),
        ("A", "C", 0.35),
    ], weight="weight")
    return g


def slow_reusable_reference(graph, budget, samples, seed):
    """Transparent NetworkX reference using the same pre-generated samples."""
    nodes = list(graph.nodes())
    edges = sorted(graph.edges(), key=lambda e: (str(e[0]), str(e[1])))
    probs = np.array([graph[u][v]["weight"] for u, v in edges])
    rng = np.random.default_rng(seed)
    occupied = rng.random((samples, len(edges))) < probs
    chosen = []
    remaining = list(range(len(edges)))

    for _ in range(budget):
        phi = np.empty(samples)
        for s in range(samples):
            live = nx.Graph()
            live.add_nodes_from(nodes)
            live.add_edges_from(edges[j] for j in np.flatnonzero(occupied[s]))
            sizes = [len(c) for c in nx.connected_components(live)]
            phi[s] = sum(x * x for x in sizes) / len(nodes)

        scores = {}
        for j in remaining:
            absent = ~occupied[:, j]
            if not absent.any():
                raise RuntimeError("reference has no absent samples")
            scores[j] = phi[absent].mean()
        best = min(remaining, key=lambda j: (scores[j], str(edges[j][0]), str(edges[j][1])))
        chosen.append(edges[best])
        occupied[:, best] = False
        remaining.remove(best)
    return chosen


def test_optimized_matches_reference_selection_order():
    g = graph_fixture()
    expected = slow_reusable_reference(g, 3, 2000, 17)
    actual = select_bpm_edges(g, 3, 2000, 17, sample_chunk_size=127)
    assert actual == expected


def test_does_not_mutate_input_graph():
    g = graph_fixture()
    before = set(g.edges(data="weight"))
    select_bpm_edges(g, 2, 500, 42)
    assert set(g.edges(data="weight")) == before


def test_reproducible():
    g = graph_fixture()
    assert select_bpm_edges(g, 3, 1000, 42) == select_bpm_edges(g, 3, 1000, 42)


def test_invalid_probability_rejected():
    g = nx.Graph()
    g.add_edge(1, 2, weight=1.2)
    with pytest.raises(ValueError):
        select_bpm_edges(g, 1, 10, 42)


def test_probability_one_edge_without_any_absent_sample_is_reported():
    g = nx.Graph()
    g.add_edge(1, 2, weight=1.0)
    with pytest.raises(RuntimeError, match="No remaining edge"):
        select_bpm_edges(g, 1, 100, 42)
