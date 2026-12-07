
import math

import networkx as nx
import numpy as np

from .ic_model import run_ic


def select_random_sources(
    graph: nx.Graph,
    source_fraction: float,
    seed: int = 42
) -> set:
    """Select random rumour sources from the graph."""

    if not 0 < source_fraction <= 1:
        raise ValueError("Source fraction must be in (0, 1].")

    nodes = sorted(graph.nodes, key=str)

    if not nodes:
        raise ValueError("Cannot select sources from an empty graph.")

    source_count = max(1, math.floor(source_fraction * len(nodes)))

    rng = np.random.default_rng(seed)

    selected = rng.choice(
        nodes,
        size=source_count,
        replace=False
    )

    return set(selected.tolist())


def estimate_spread(
    graph: nx.Graph,
    initial_sources: set,
    repetitions: int = 100,
    seed: int = 42
) -> float:
    """Estimate mean spread using Monte Carlo simulations."""

    if repetitions < 1:
        raise ValueError("Repetitions must be at least 1.")

    seed_sequence = np.random.SeedSequence(seed)
    child_seeds = seed_sequence.spawn(repetitions)

    spread_values = []

    for child_seed in child_seeds:

        simulation_seed = int(
            child_seed.generate_state(1)[0]
        )

        active_nodes = run_ic(
            graph,
            initial_sources,
            seed=simulation_seed
        )

        spread_values.append(len(active_nodes))

    return float(np.mean(spread_values))
