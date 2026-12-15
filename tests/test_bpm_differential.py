
import networkx as nx
import numpy as np
import pytest

from rumor_minimization.algorithms.baselines import (
    _calculate_contamination_scipy,
)


def calculate_contamination_networkx(
    edges,
    number_of_nodes,
):
    """Reference contamination calculation using NetworkX."""

    graph = nx.Graph()
    graph.add_nodes_from(range(number_of_nodes))
    graph.add_edges_from(edges)

    component_sizes = [
        len(component)
        for component in nx.connected_components(graph)
    ]

    return (
        sum(size ** 2 for size in component_sizes)
        / number_of_nodes
    )


def test_scipy_matches_networkx_on_sample_graphs():

    number_of_nodes = 8

    edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 6),
        (6, 7),
        (0, 7),
        (1, 5),
    ]

    u_idx = np.array([u for u, v in edges], dtype=np.int32)
    v_idx = np.array([v for u, v in edges], dtype=np.int32)

    # Test multiple sampled live-edge configurations.
    samples = [
        [],
        [0],
        [0, 1, 2],
        [0, 1, 2, 3, 4],
        list(range(len(edges))),
        [0, 2, 4, 6, 8],
    ]

    for live in samples:

        live_array = np.array(live, dtype=np.int64)

        scipy_value = _calculate_contamination_scipy(
            live_array,
            u_idx,
            v_idx,
            number_of_nodes,
        )

        live_edges = [
            edges[index]
            for index in live
        ]

        networkx_value = calculate_contamination_networkx(
            live_edges,
            number_of_nodes,
        )

        assert scipy_value == pytest.approx(
            networkx_value,
            abs=1e-12,
        )


def test_scipy_matches_networkx_for_random_samples():

    rng = np.random.default_rng(42)

    number_of_nodes = 30

    edges = [
        (u, v)
        for u in range(number_of_nodes)
        for v in range(u + 1, number_of_nodes)
        if rng.random() < 0.12
    ]

    u_idx = np.array([u for u, v in edges], dtype=np.int32)
    v_idx = np.array([v for u, v in edges], dtype=np.int32)

    for _ in range(100):

        live = np.flatnonzero(
            rng.random(len(edges)) < 0.5
        )

        scipy_value = _calculate_contamination_scipy(
            live,
            u_idx,
            v_idx,
            number_of_nodes,
        )

        live_edges = [
            edges[index]
            for index in live
        ]

        networkx_value = calculate_contamination_networkx(
            live_edges,
            number_of_nodes,
        )

        assert scipy_value == pytest.approx(
            networkx_value,
            abs=1e-12,
        )
