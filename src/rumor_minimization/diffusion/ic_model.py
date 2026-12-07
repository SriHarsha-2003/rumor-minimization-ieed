
import networkx as nx
import numpy as np


def run_ic(
    graph: nx.Graph,
    initial_sources: set,
    seed: int = 42
) -> set:
    """Run one Independent Cascade simulation."""

    if graph.is_directed():
        raise ValueError("IC implementation expects an undirected graph.")

    if not initial_sources:
        raise ValueError("At least one source node is required.")

    if not initial_sources.issubset(graph.nodes):
        raise ValueError("Source nodes must belong to the graph.")

    rng = np.random.default_rng(seed)

    # Initialize active and newly activated nodes.
    active = set(initial_sources)
    newly_active = set(initial_sources)

    # Process one timestamp at a time.
    while newly_active:

        next_active = set()

        for node in sorted(newly_active, key=str):

            for neighbour in sorted(graph.neighbors(node), key=str):

                if neighbour in active:
                    continue

                probability = graph[node][neighbour]["weight"]

                if rng.random() < probability:
                    next_active.add(neighbour)

        active.update(next_active)
        newly_active = next_active

    return active
