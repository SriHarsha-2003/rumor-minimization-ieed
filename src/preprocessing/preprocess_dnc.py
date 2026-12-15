
from pathlib import Path
from collections import defaultdict
import csv
import json
import pickle
import networkx as nx


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data/raw/dnc/email-dnc.edges"
OUTPUT_DIR = PROJECT_ROOT / "data/processed"

GRAPH_FILE = OUTPUT_DIR / "dnc_graph.pkl"
EDGE_FILE = OUTPUT_DIR / "dnc_edges_interactions.csv"
REPORT_FILE = OUTPUT_DIR / "dnc_validation.json"

EXPECTED_NODES = 2029
EXPECTED_EDGES = 4384


# --------------------------------------------------
# STEP 1: READ AND AGGREGATE INTERACTIONS
# --------------------------------------------------

def load_dnc_interactions():

    pair_data = defaultdict(
        lambda: {
            "interaction_count": 0,
            "first_timestamp": None,
            "last_timestamp": None
        }
    )

    total_records = 0
    self_loop_records = 0
    observed_nodes = set()

    with open(INPUT_FILE, "r", encoding="utf-8-sig") as file:

        reader = csv.reader(file)

        for row in reader:

            if len(row) != 3:
                continue

            source, destination, timestamp = map(int, row)

            total_records += 1

            observed_nodes.update([source, destination])

            if not (1 <= source <= EXPECTED_NODES):
                raise ValueError(f"Unexpected source ID: {source}")

            if not (1 <= destination <= EXPECTED_NODES):
                raise ValueError(f"Unexpected destination ID: {destination}")

            # Exclude self-loops
            if source == destination:
                self_loop_records += 1
                continue

            # Aggregate reciprocal interactions into one undirected edge
            edge = tuple(sorted((source, destination)))

            data = pair_data[edge]

            data["interaction_count"] += 1

            if data["first_timestamp"] is None:
                data["first_timestamp"] = timestamp
                data["last_timestamp"] = timestamp
            else:
                data["first_timestamp"] = min(
                    data["first_timestamp"], timestamp
                )
                data["last_timestamp"] = max(
                    data["last_timestamp"], timestamp
                )

    return (
        pair_data,
        total_records,
        self_loop_records,
        observed_nodes
    )


# --------------------------------------------------
# STEP 2: CONSTRUCT GRAPH
# --------------------------------------------------

def construct_graph(pair_data):

    G = nx.Graph()

    # Include all 2029 vertices, including isolated vertices
    G.add_nodes_from(range(1, EXPECTED_NODES + 1))

    for (u, v), data in pair_data.items():

        G.add_edge(
            u,
            v,
            interaction_count=data["interaction_count"],
            first_timestamp=data["first_timestamp"],
            last_timestamp=data["last_timestamp"]
        )

    return G


# --------------------------------------------------
# STEP 3: VALIDATE GRAPH
# --------------------------------------------------

def validate_graph(G, pair_data, total_records,
                   self_loop_records, observed_nodes):

    degrees = dict(G.degree())

    isolates = list(nx.isolates(G))

    largest_component = max(
        nx.connected_components(G),
        key=len
    )

    largest_subgraph = G.subgraph(largest_component)

    interaction_counts = [
        data["interaction_count"]
        for _, _, data in G.edges(data=True)
    ]

    validation = {

        "total_email_records": total_records,

        "observed_nodes": len(observed_nodes),

        "declared_nodes": G.number_of_nodes(),

        "missing_observed_node_ids": (
            EXPECTED_NODES - len(observed_nodes)
        ),

        "edges": G.number_of_edges(),

        "self_loop_records_removed": self_loop_records,

        "total_non_self_loop_interactions": sum(
            interaction_counts
        ),

        "isolated_nodes_after_self_loop_removal": len(isolates),

        "average_degree": (
            sum(degrees.values()) / G.number_of_nodes()
        ),

        "maximum_degree": max(degrees.values()),

        "connected_components": nx.number_connected_components(G),

        "largest_component_nodes": len(largest_component),

        "largest_component_edges": largest_subgraph.number_of_edges(),

        "largest_component_diameter": nx.diameter(largest_subgraph),

        "average_local_clustering": nx.average_clustering(G),

        "global_transitivity": nx.transitivity(G),

        "average_interaction_count": (
            sum(interaction_counts) / len(interaction_counts)
        ),

        "maximum_interaction_count": max(interaction_counts)
    }

    return validation


# --------------------------------------------------
# STEP 4: SAVE OUTPUTS
# --------------------------------------------------

def save_outputs(G, validation):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(GRAPH_FILE, "wb") as file:

        pickle.dump(G, file, protocol=pickle.HIGHEST_PROTOCOL)

    with open(EDGE_FILE, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "source",
            "destination",
            "interaction_count",
            "first_timestamp",
            "last_timestamp"
        ])

        for u, v, data in sorted(G.edges(data=True)):

            writer.writerow([
                u,
                v,
                data["interaction_count"],
                data["first_timestamp"],
                data["last_timestamp"]
            ])

    with open(REPORT_FILE, "w", encoding="utf-8") as file:

        json.dump(validation, file, indent=4)


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    print("=" * 55)
    print("DNC DATASET PREPROCESSING")
    print("=" * 55)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    (
        pair_data,
        total_records,
        self_loop_records,
        observed_nodes
    ) = load_dnc_interactions()

    G = construct_graph(pair_data)

    validation = validate_graph(
        G,
        pair_data,
        total_records,
        self_loop_records,
        observed_nodes
    )

    print("\nDNC GRAPH VALIDATION")

    for key, value in validation.items():
        print(f"{key:45}: {value}")

    # Structural checks
    assert G.number_of_nodes() == EXPECTED_NODES

    assert G.number_of_edges() == EXPECTED_EDGES

    assert nx.number_of_selfloops(G) == 0

    assert all(
        data["interaction_count"] > 0
        for _, _, data in G.edges(data=True)
    )

    save_outputs(G, validation)

    print("\n" + "=" * 55)
    print("DNC STRUCTURAL PREPROCESSING COMPLETED")
    print("=" * 55)

    print("\nGenerated files:")
    print(GRAPH_FILE)
    print(EDGE_FILE)
    print(REPORT_FILE)


if __name__ == "__main__":
    main()
