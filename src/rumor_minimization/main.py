
import argparse
from pathlib import Path

import networkx as nx

from rumor_minimization.experiments.runner import run_experiment
from rumor_minimization.experiments.evaluation import summarize_results
from rumor_minimization.graph.loader import load_edge_list
from rumor_minimization.graph.graph_utils import print_graph_statistics
from rumor_minimization.utils.config import load_config
from rumor_minimization.utils.logger import get_logger
from rumor_minimization.utils.random_utils import set_seed


def create_quick_graph() -> nx.Graph:
    """Create a small network for testing the complete pipeline."""

    graph = nx.Graph()

    edges = [
        ("A", "B", 0.8),
        ("A", "C", 0.6),
        ("B", "C", 0.5),
        ("B", "D", 0.7),
        ("C", "D", 0.4),
        ("C", "E", 0.9),
        ("D", "E", 0.5),
        ("D", "F", 0.6),
        ("E", "F", 0.8),
        ("F", "G", 0.7),
        ("G", "H", 0.5),
        ("F", "H", 0.4),
    ]

    graph.add_weighted_edges_from(
        edges,
        weight="weight"
    )

    return graph


def main() -> None:
    """Execute the rumour minimization project."""

    parser = argparse.ArgumentParser(
        description="Rumour Minimization using IEED"
    )

    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run a small pipeline test"
    )

    parser.add_argument(
        "--dataset",
        type=str,
        help="Path to a preprocessed weighted CSV dataset"
    )

    parser.add_argument(
        "--network-name",
        type=str,
        default="CUSTOM",
        help="Dataset name"
    )

    args = parser.parse_args()

    logger = get_logger("rumor_minimization")

    # Load the project configuration.
    config = load_config("configs/default.yaml")

    seed = config["project"]["seed"]
    set_seed(seed)

    if args.quick:

        logger.info("Starting quick pipeline test")

        graph = create_quick_graph()
        network_name = "QUICK"

    else:

        if not args.dataset:
            parser.error("--dataset is required unless --quick is used.")

        logger.info("Loading dataset: %s", args.dataset)

        graph = load_edge_list(
            args.dataset,
            source_col=config["graph"]["source_column"],
            target_col=config["graph"]["target_column"],
            weight_col=config["graph"]["weight_column"]
        )

        network_name = args.network_name

    # Inspect the input network.
    print_graph_statistics(graph)

    # Execute the experimental pipeline.
    raw_results = run_experiment(
        graph=graph,
        config=config,
        network_name=network_name,
        quick=args.quick
    )

    # Aggregate repeated experimental observations.
    summary = summarize_results(raw_results)

    output_directory = Path("outputs")

    if not output_directory.is_dir():
        raise FileNotFoundError(
            "The existing outputs directory was not found."
        )

    suffix = "quick" if args.quick else "full"

    raw_path = output_directory / f"{network_name}_{suffix}_raw.csv"
    summary_path = output_directory / f"{network_name}_{suffix}_summary.csv"

    raw_results.to_csv(raw_path, index=False)
    summary.to_csv(summary_path, index=False)

    logger.info("Experimental execution completed")
    logger.info("Raw results saved to: %s", raw_path)
    logger.info("Summary saved to: %s", summary_path)

    print("\n========== EXPERIMENT SUMMARY ==========")
    print(summary.to_string(index=False))
    print("========================================")


if __name__ == "__main__":
    main()
