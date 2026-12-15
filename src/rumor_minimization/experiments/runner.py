
import math

import networkx as nx
import numpy as np
import pandas as pd

from rumor_minimization.algorithms.baselines import (
    BASELINE_METHODS,
    rank_edges,
    select_bpm_edges,
)
from rumor_minimization.algorithms.ieed import select_critical_edges
from rumor_minimization.diffusion.simulation import (
    estimate_spread,
    select_random_sources,
)
from rumor_minimization.metrics.containment import (
    calculate_containment_factor,
)


METHODS = BASELINE_METHODS + ["IEED"]


def _get_edge_budget(number_of_edges: int, fraction: float) -> int:
    """Convert a blocking fraction into an edge count."""

    if not 0 < fraction <= 1:
        raise ValueError("Blocking fraction must be in (0, 1].")

    return max(
        1,
        min(number_of_edges, math.floor(number_of_edges * fraction))
    )


def _get_rankings(
    graph: nx.Graph,
    maximum_budget: int,
    seed: int,
    bpm_samples: int = 10_000,
) -> dict:
    """Calculate edge selections for all methods."""

    rankings = {}

    # Static-ranking baselines.
    for method in BASELINE_METHODS:
        if method == "BPM":
            continue

        rankings[method] = rank_edges(
            graph,
            method,
            seed=seed,
        )

    # Iterative BPM selection.
    rankings["BPM"] = select_bpm_edges(
        graph,
        budget=maximum_budget,
        samples=bpm_samples,
        seed=seed,
    )

    # Iterative IEED selection.
    rankings["IEED"] = select_critical_edges(
        graph,
        budget=maximum_budget,
    )

    return rankings


def _run_experiment(
    graph: nx.Graph,
    network_name: str,
    experiment_name: str,
    source_fractions: list,
    block_fractions: list,
    source_repetitions: int,
    diffusion_repetitions: int,
    seed: int,
    rankings: dict,
) -> list:
    """Execute one experimental configuration."""

    number_of_edges = graph.number_of_edges()

    if number_of_edges == 0:
        raise ValueError("Experimental graph must contain edges.")

    budgets = {
        fraction: _get_edge_budget(number_of_edges, fraction)
        for fraction in block_fractions
    }

    maximum_budget = max(budgets.values())


    records = []

    for source_fraction in source_fractions:

        containment_values = {
            (method, fraction): []
            for method in METHODS
            for fraction in block_fractions
        }

        for repetition in range(source_repetitions):

            source_seed = seed + repetition

            sources = select_random_sources(
                graph,
                source_fraction,
                seed=source_seed,
            )

            original_spread = estimate_spread(
                graph,
                sources,
                repetitions=diffusion_repetitions,
                seed=source_seed,
            )

            for fraction, budget in budgets.items():

                for method in METHODS:

                    selected_edges = rankings[method][:budget]

                    blocked_graph = graph.copy()
                    blocked_graph.remove_edges_from(selected_edges)

                    blocked_spread = estimate_spread(
                        blocked_graph,
                        sources,
                        repetitions=diffusion_repetitions,
                        seed=source_seed,
                    )

                    factor = calculate_containment_factor(
                        original_spread,
                        blocked_spread,
                    )

                    containment_values[
                        (method, fraction)
                    ].append(factor)

        for (method, fraction), values in containment_values.items():

            for value in values:
                records.append({
                    "experiment": experiment_name,
                    "network": network_name,
                    "method": method,
                    "source_fraction": source_fraction,
                    "block_fraction": fraction,
                    "containment_factor": value,
                })

    return records



def run_experiment(
    graph: nx.Graph,
    config: dict,
    network_name: str = "CUSTOM",
    quick: bool = False,
) -> pd.DataFrame:
    """Run both paper experiments or a small smoke test."""

    if graph.is_directed():
        raise ValueError("Experimental graph must be undirected.")

    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        raise ValueError("Experimental graph must contain nodes and edges.")

    experiment_config = config["experiments"]
    diffusion_config = config["diffusion"]

    seed = config["project"]["seed"]

    # QUICK EXPERIMENT
    if quick:
        source_fractions = [0.25]
        block_fractions = [0.25]
        source_repetitions = 2
        diffusion_repetitions = diffusion_config["quick_repetitions"]
        bpm_samples = diffusion_config["quick_bpm_samples"]

        maximum_budget = _get_edge_budget(
            graph.number_of_edges(),
            max(block_fractions),
        )
        print("Calculating rankings for both experiments...")
        rankings = _get_rankings(
            graph,
            maximum_budget,
            seed,
            bpm_samples=bpm_samples,
        )

        records = _run_experiment(
            graph=graph,
            network_name=network_name,
            experiment_name="QUICK",
            source_fractions=source_fractions,
            block_fractions=block_fractions,
            source_repetitions=source_repetitions,
            diffusion_repetitions=diffusion_repetitions,
            seed=seed,
            rankings=rankings,
        )

        return pd.DataFrame(records)

    # EXPERIMENT 1: Vary blocking budget.
    blocking_fractions = np.round(
        np.arange(
            experiment_config["minimum_block_fraction"],
            experiment_config["maximum_block_fraction"] + 0.0001,
            experiment_config["block_fraction_step"],
        ),
        4,
    ).tolist()

    # EXPERIMENT 2: Vary source size.
    source_fractions = [
        round(value, 2)
        for value in np.arange(0.01, 0.051, 0.01)
    ]

    second_blocking_fractions = [0.10, 0.20]

    # Determine the maximum budget required by either experiment.
    all_blocking_fractions = (
        blocking_fractions + second_blocking_fractions
    )

    maximum_budget = max(
        _get_edge_budget(graph.number_of_edges(), fraction)
        for fraction in all_blocking_fractions
    )

    # Calculate rankings ONCE and reuse them in both experiments.
    rankings = _get_rankings(
        graph,
        maximum_budget,
        seed,
        bpm_samples=diffusion_config["bpm_samples"],
    )

    # EXPERIMENT 1
    first_experiment = _run_experiment(
        graph=graph,
        network_name=network_name,
        experiment_name="BLOCKING_BUDGET",
        source_fractions=[
            experiment_config["source_fraction"],
            experiment_config["source_fraction_alternative"],
        ],
        block_fractions=blocking_fractions,
        source_repetitions=experiment_config["source_repetitions"],
        diffusion_repetitions=diffusion_config["repetitions"],
        bpm_samples=diffusion_config["bpm_samples"],
        seed=seed,
        rankings=rankings,
    )

    # EXPERIMENT 2
    second_experiment = _run_experiment(
        graph=graph,
        network_name=network_name,
        experiment_name="SOURCE_SIZE",
        source_fractions=source_fractions,
        block_fractions=second_blocking_fractions,
        source_repetitions=experiment_config["source_repetitions"],
        diffusion_repetitions=diffusion_config["repetitions"],
        bpm_samples=diffusion_config["bpm_samples"],
        seed=seed + 100000,
        rankings=rankings,
    )

    return pd.DataFrame(
        first_experiment + second_experiment
    )
