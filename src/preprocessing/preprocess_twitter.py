"""Preprocess the Garimella iPhone/Samsung Twitter networks.

The raw files contain directed interaction records:
    node1<TAB>node2<TAB>p_side1[<TAB>p_side2]

The IEED implementation in this project requires an undirected NetworkX
Graph and one IC probability ('weight') per edge. To preserve the raw
probabilities while making the conversion explicit, reciprocal directional
probabilities are combined using the independent-opportunity union rule:

    p_undirected = 1 - product(1 - p_direction)

For heterogeneous data this operation is applied independently to side 1
and side 2. The generated side-specific graphs are separate experiments.

This symmetrization is a modelling assumption, not an exact representation
of a directed IC process. See the validation JSON for the policy used.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import networkx as nx


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "twitter"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

CORRELATED_FILE = RAW_DIR / "iphone_samsung_network_correlated.txt.gz"
HETEROGENEOUS_FILE = RAW_DIR / "iphone_samsung_network_heterogeneous.txt.gz"
SIDE1_SEEDS_FILE = RAW_DIR / "side1_seeds.txt"
SIDE2_SEEDS_FILE = RAW_DIR / "side2_seeds.txt"

POLICY = (
    "Convert directed records to an undirected edge. For each side, combine "
    "the probabilities of available directions as 1 - product(1-p). "
    "This assumes independent directional opportunities and is an explicit "
    "symmetrization approximation required by the undirected IEED/IC code."
)


def read_seed_file(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(path)
    # The source files are newline-delimited usernames. Preserve case and
    # spelling; only strip surrounding whitespace and ignore blank lines.
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _read_network(path: Path, expected_columns: int) -> tuple[list[tuple], set[str]]:
    if not path.is_file():
        raise FileNotFoundError(path)

    records: list[tuple] = []
    nodes: set[str] = set()

    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter="\t")
        for line_number, row in enumerate(reader, start=1):
            if not row or not any(value.strip() for value in row):
                continue
            if len(row) != expected_columns:
                raise ValueError(
                    f"{path.name}:{line_number}: expected {expected_columns} "
                    f"columns, found {len(row)}"
                )

            u, v = row[0].strip(), row[1].strip()
            if not u or not v:
                raise ValueError(f"{path.name}:{line_number}: empty node ID")
            if u == v:
                raise ValueError(f"{path.name}:{line_number}: self-loop {u!r}")

            try:
                probabilities = tuple(float(value) for value in row[2:])
            except ValueError as exc:
                raise ValueError(
                    f"{path.name}:{line_number}: non-numeric probability"
                ) from exc

            for probability in probabilities:
                if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
                    raise ValueError(
                        f"{path.name}:{line_number}: probability outside [0,1]: "
                        f"{probability}"
                    )

            records.append((u, v, *probabilities))
            nodes.update((u, v))

    if not records:
        raise ValueError(f"No network records found in {path}")
    return records, nodes


def _aggregate_undirected(records: Iterable[tuple], probability_count: int):
    """Combine reciprocal directional records into one undirected edge."""
    directional: dict[tuple[str, str], tuple[float, ...]] = {}
    pair_probabilities: dict[tuple[str, str], list[list[float]]] = defaultdict(
        lambda: [[] for _ in range(probability_count)]
    )

    for row in records:
        u, v, *probabilities = row
        if (u, v) in directional:
            raise ValueError(f"Duplicate directed record encountered: {(u, v)}")
        directional[(u, v)] = tuple(probabilities)
        pair = (u, v) if u < v else (v, u)
        for index, probability in enumerate(probabilities):
            pair_probabilities[pair][index].append(probability)

    aggregated = {}
    reciprocal_pairs = 0
    for pair, columns in pair_probabilities.items():
        u, v = pair
        if (u, v) in directional and (v, u) in directional:
            reciprocal_pairs += 1
        # Probability of at least one successful directional opportunity.
        combined = tuple(
            1.0 - math.prod(1.0 - p for p in values)
            for values in columns
        )
        aggregated[pair] = combined

    return aggregated, reciprocal_pairs, len(directional)


def _make_graph(aggregated: dict, nodes: set[str], side_index: int) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(sorted(nodes))
    for (u, v), probabilities in sorted(aggregated.items()):
        probability = float(probabilities[side_index])
        graph.add_edge(u, v, weight=probability)
    return graph


def _validate_graph(graph: nx.Graph, seeds: list[str], label: str) -> dict:
    if graph.is_directed():
        raise AssertionError(f"{label}: graph must be undirected")
    if nx.number_of_selfloops(graph):
        raise AssertionError(f"{label}: self-loops detected")
    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        raise AssertionError(f"{label}: empty graph")

    invalid = [
        (u, v, data.get("weight"))
        for u, v, data in graph.edges(data=True)
        if "weight" not in data
        or not math.isfinite(float(data["weight"]))
        or not 0.0 <= float(data["weight"]) <= 1.0
    ]
    if invalid:
        raise AssertionError(f"{label}: invalid edge probabilities: {invalid[:5]}")

    missing_seeds = sorted(set(seeds) - set(graph.nodes))
    if missing_seeds:
        raise AssertionError(
            f"{label}: {len(missing_seeds)} seed IDs missing from graph: "
            f"{missing_seeds[:10]}"
        )

    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    lcc = graph.subgraph(components[0]).copy()
    weights = [data["weight"] for _, _, data in graph.edges(data=True)]

    return {
        "dataset": label,
        "graph_type": "networkx.Graph",
        "directed": False,
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "connected_components": len(components),
        "largest_component_nodes": lcc.number_of_nodes(),
        "largest_component_edges": lcc.number_of_edges(),
        "isolated_nodes": len(list(nx.isolates(graph))),
        "self_loops": nx.number_of_selfloops(graph),
        "minimum_weight": min(weights),
        "maximum_weight": max(weights),
        "mean_weight": sum(weights) / len(weights),
        "seed_entries": len(seeds),
        "unique_seeds": len(set(seeds)),
        "seeds_present": len(set(seeds) & set(graph.nodes)),
        "missing_seeds": missing_seeds,
    }


def _save_variant(name: str, graph: nx.Graph, validation: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pkl_path = OUTPUT_DIR / f"{name}_graph.pkl"
    csv_path = OUTPUT_DIR / f"{name}_edges_weighted.csv"
    json_path = OUTPUT_DIR / f"{name}_validation.json"

    with pkl_path.open("wb") as handle:
        pickle.dump(graph, handle, protocol=pickle.HIGHEST_PROTOCOL)

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["source", "target", "weight"])
        for u, v, data in sorted(graph.edges(data=True), key=lambda e: (e[0], e[1])):
            writer.writerow([u, v, format(data["weight"], ".17g")])

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(validation, handle, indent=4)


def main() -> None:
    print("=" * 64)
    print("TWITTER DATASET PREPROCESSING")
    print("=" * 64)

    side1_seeds = read_seed_file(SIDE1_SEEDS_FILE)
    side2_seeds = read_seed_file(SIDE2_SEEDS_FILE)

    correlated_records, correlated_nodes = _read_network(CORRELATED_FILE, 3)
    heterogeneous_records, heterogeneous_nodes = _read_network(HETEROGENEOUS_FILE, 4)

    if correlated_nodes != heterogeneous_nodes:
        raise AssertionError("Correlated and heterogeneous node sets differ")

    corr_agg, corr_reciprocal, corr_directed = _aggregate_undirected(
        correlated_records, 1
    )
    het_agg, het_reciprocal, het_directed = _aggregate_undirected(
        heterogeneous_records, 2
    )

    # All 120 distinct seed usernames must be represented in the graph.
    all_seeds = sorted(set(side1_seeds) | set(side2_seeds))
    missing = sorted(set(all_seeds) - correlated_nodes)
    if missing:
        raise AssertionError(f"Seed IDs absent from Twitter graph: {missing}")

    correlated_graph = _make_graph(corr_agg, correlated_nodes, side_index=0)
    heterogeneous_side1_graph = _make_graph(het_agg, heterogeneous_nodes, side_index=0)
    heterogeneous_side2_graph = _make_graph(het_agg, heterogeneous_nodes, side_index=1)

    common_metadata = {
        "raw_directed_records": len(correlated_records),
        "unique_directed_pairs": corr_directed,
        "unique_undirected_pairs": len(corr_agg),
        "reciprocal_undirected_pairs": corr_reciprocal,
        "symmetrization_policy": POLICY,
        "seed_side1_entries": len(side1_seeds),
        "seed_side1_unique": len(set(side1_seeds)),
        "seed_side2_entries": len(side2_seeds),
        "seed_side2_unique": len(set(side2_seeds)),
        "seed_overlap": len(set(side1_seeds) & set(side2_seeds)),
        "total_distinct_seeds": len(all_seeds),
    }

    reports = {
        "twitter_correlated": _validate_graph(
            correlated_graph, all_seeds, "twitter_correlated"
        ),
        "twitter_heterogeneous_side1": _validate_graph(
            heterogeneous_side1_graph, all_seeds, "twitter_heterogeneous_side1"
        ),
        "twitter_heterogeneous_side2": _validate_graph(
            heterogeneous_side2_graph, all_seeds, "twitter_heterogeneous_side2"
        ),
    }

    # Save graph artifacts. Each CSV follows the project's common
    # source,target,weight schema used by the graph loader and IC simulator.
    for name, graph in [
        ("twitter_correlated", correlated_graph),
        ("twitter_heterogeneous_side1", heterogeneous_side1_graph),
        ("twitter_heterogeneous_side2", heterogeneous_side2_graph),
    ]:
        report = {**common_metadata, **reports[name]}
        _save_variant(name, graph, report)
        print(
            f"{name}: nodes={graph.number_of_nodes()}, "
            f"edges={graph.number_of_edges()}, "
            f"components={nx.number_connected_components(graph)}"
        )

    seed_report = {
        "side1_seeds": side1_seeds,
        "side2_seeds": side2_seeds,
        "side1_unique": sorted(set(side1_seeds)),
        "side2_unique": sorted(set(side2_seeds)),
        "overlap": sorted(set(side1_seeds) & set(side2_seeds)),
        "total_distinct_seeds": all_seeds,
        "all_seed_ids_present_in_graph": True,
    }
    with (OUTPUT_DIR / "twitter_seeds.json").open("w", encoding="utf-8") as handle:
        json.dump(seed_report, handle, indent=4)

    print("\nSeed validation: PASS")
    print(f"Side 1 entries: {len(side1_seeds)} ({len(set(side1_seeds))} unique)")
    print(f"Side 2 entries: {len(side2_seeds)} ({len(set(side2_seeds))} unique)")
    print(f"Distinct seeds: {len(all_seeds)}")
    print("\nTwitter preprocessing completed successfully.")


if __name__ == "__main__":
    main()
