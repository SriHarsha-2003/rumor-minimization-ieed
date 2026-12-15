
from pathlib import Path
import csv
import json
import pickle
import random
import networkx as nx


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data/raw/urv/email.txt"
OUTPUT_DIR = PROJECT_ROOT / "data/processed"

GRAPH_FILE = OUTPUT_DIR / "urv_graph.pkl"
EDGE_FILE = OUTPUT_DIR / "urv_edges_weighted.csv"
REPORT_FILE = OUTPUT_DIR / "urv_validation.json"

RANDOM_SEED = 42

EXPECTED_NODES = 1133
EXPECTED_EDGES = 5451


# --------------------------------------------------
# STEP 1: READ ORIGINAL DATASET
# --------------------------------------------------

def load_urv_edges(file_path):

    all_nodes = set()
    unique_edges = set()

    total_records = 0
    self_loops = 0

    with open(file_path, "r", encoding="utf-8") as file:

        for line in file:

            parts = line.split()

            if len(parts) < 2:
                continue

            source = int(parts[0])
            destination = int(parts[1])

            total_records += 1

            all_nodes.add(source)
            all_nodes.add(destination)

            # Remove self-loops
            if source == destination:
                self_loops += 1
                continue

            # Canonical representation of undirected edge
            edge = tuple(sorted((source, destination)))

            unique_edges.add(edge)

    return all_nodes, unique_edges, total_records, self_loops


# --------------------------------------------------
# STEP 2: CONSTRUCT UNDIRECTED GRAPH
# --------------------------------------------------

def construct_graph(nodes, edges):

    G = nx.Graph()

    G.add_nodes_from(nodes)

    G.add_edges_from(edges)

    return G


# --------------------------------------------------
# STEP 3: ASSIGN RANDOM EDGE WEIGHTS
# --------------------------------------------------

def assign_weights(G):

    rng = random.Random(RANDOM_SEED)

    for u, v in sorted(G.edges()):

        G[u][v]["weight"] = rng.uniform(0.0, 1.0)

    return G


# --------------------------------------------------
# STEP 4: VALIDATE GRAPH
# --------------------------------------------------

def validate_graph(G):

    degrees = dict(G.degree())

    validation = {

        "nodes": G.number_of_nodes(),

        "edges": G.number_of_edges(),

        "average_degree": (
            sum(degrees.values()) / G.number_of_nodes()
        ),

        "maximum_degree": max(degrees.values()),

        "self_loops": nx.number_of_selfloops(G),

        "connected_components": nx.number_connected_components(G),

        "diameter": (
            nx.diameter(G) if nx.is_connected(G) else None
        ),

        "average_local_clustering": nx.average_clustering(G),

        "global_transitivity": nx.transitivity(G),

        "minimum_weight": min(
            data["weight"] for _, _, data in G.edges(data=True)
        ),

        "maximum_weight": max(
            data["weight"] for _, _, data in G.edges(data=True)
        ),

        "random_seed": RANDOM_SEED,

        "weight_distribution": "Uniform(0, 1)"
    }

    return validation


# --------------------------------------------------
# STEP 5: SAVE PROCESSED GRAPH AND EDGE LIST
# --------------------------------------------------

def save_outputs(G, validation):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save graph using Python pickle
    with open(GRAPH_FILE, "wb") as file:

        pickle.dump(G, file, protocol=pickle.HIGHEST_PROTOCOL)

    # Save weighted edge list
    with open(EDGE_FILE, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow(["source", "destination", "weight"])

        for u, v, data in sorted(
            G.edges(data=True),
            key=lambda edge: (edge[0], edge[1])
        ):

            writer.writerow([u, v, data["weight"]])

    # Save validation report
    with open(REPORT_FILE, "w", encoding="utf-8") as file:

        json.dump(validation, file, indent=4)


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    print("=" * 55)
    print("URV DATASET PREPROCESSING")
    print("=" * 55)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    nodes, edges, records, self_loops = load_urv_edges(
        INPUT_FILE
    )

    print("\nOriginal dataset:")
    print(f"Total records       : {records}")
    print(f"Unique nodes        : {len(nodes)}")
    print(f"Unique undirected edges: {len(edges)}")
    print(f"Self-loop records   : {self_loops}")

    G = construct_graph(nodes, edges)

    G = assign_weights(G)

    validation = validate_graph(G)

    print("\nFinal graph validation:")

    for key, value in validation.items():

        print(f"{key:30}: {value}")

    # Verify dimensions against the base paper
    assert G.number_of_nodes() == EXPECTED_NODES, (
        "Node count does not match the base paper."
    )

    assert G.number_of_edges() == EXPECTED_EDGES, (
        "Edge count does not match the base paper."
    )

    assert nx.is_connected(G), (
        "URV graph is not connected."
    )

    assert all(
        0.0 <= data["weight"] <= 1.0
        for _, _, data in G.edges(data=True)
    ), "Invalid edge probability detected."

    save_outputs(G, validation)

    print("\n" + "=" * 55)
    print("URV PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 55)

    print("\nGenerated files:")
    print(GRAPH_FILE)
    print(EDGE_FILE)
    print(REPORT_FILE)


if __name__ == "__main__":
    main()
