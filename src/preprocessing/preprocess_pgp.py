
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

INPUT_FILE = PROJECT_ROOT / "data/raw/pgp/PGPgiantcompo.net"
OUTPUT_DIR = PROJECT_ROOT / "data/processed"

GRAPH_FILE = OUTPUT_DIR / "pgp_graph.pkl"
EDGE_FILE = OUTPUT_DIR / "pgp_edges_weighted.csv"
REPORT_FILE = OUTPUT_DIR / "pgp_validation.json"

RANDOM_SEED = 42

EXPECTED_NODES = 10680
EXPECTED_EDGES = 24316


# --------------------------------------------------
# STEP 1: PARSE PAJEK FILE
# --------------------------------------------------

def load_pgp_network(file_path):

    edges = set()
    declared_nodes = 0
    total_edge_records = 0

    section = None

    with open(file_path, "r", encoding="utf-8") as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            lower = line.lower()

            if lower.startswith("*vertices"):
                declared_nodes = int(line.split()[1])
                section = "vertices"
                continue

            if lower.startswith("*arcs") or lower.startswith("*edges"):
                section = "edges"
                continue

            if line.startswith("*"):
                section = None
                continue

            if section == "edges":

                parts = line.split()

                if len(parts) < 2:
                    continue

                source = int(parts[0])
                destination = int(parts[1])

                total_edge_records += 1

                if source == destination:
                    continue

                # Canonical undirected edge
                edge = tuple(sorted((source, destination)))

                edges.add(edge)

    return declared_nodes, edges, total_edge_records


# --------------------------------------------------
# STEP 2: CONSTRUCT UNDIRECTED GRAPH
# --------------------------------------------------

def construct_graph(node_count, edges):

    G = nx.Graph()

    # Preserve all declared vertices, including isolated nodes
    G.add_nodes_from(range(1, node_count + 1))

    G.add_edges_from(edges)

    return G


# --------------------------------------------------
# STEP 3: ASSIGN RANDOM EDGE WEIGHTS
# --------------------------------------------------

def assign_weights(G):

    rng = random.Random(RANDOM_SEED)

    for u, v in sorted(G.edges()):

        G[u][v]["weight"] = rng.uniform(0.0, 0.1)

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

        "weight_distribution": "Uniform(0, 0.1)"
    }

    return validation


# --------------------------------------------------
# STEP 5: SAVE OUTPUTS
# --------------------------------------------------

def save_outputs(G, validation):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(GRAPH_FILE, "wb") as file:

        pickle.dump(G, file, protocol=pickle.HIGHEST_PROTOCOL)

    with open(EDGE_FILE, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow(["source", "destination", "weight"])

        for u, v, data in sorted(
            G.edges(data=True),
            key=lambda edge: (edge[0], edge[1])
        ):

            writer.writerow([u, v, data["weight"]])

    with open(REPORT_FILE, "w", encoding="utf-8") as file:

        json.dump(validation, file, indent=4)


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    print("=" * 55)
    print("PGP DATASET PREPROCESSING")
    print("=" * 55)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    node_count, edges, total_records = load_pgp_network(
        INPUT_FILE
    )

    print("\nOriginal dataset:")
    print(f"Declared nodes        : {node_count}")
    print(f"Total arc records     : {total_records}")
    print(f"Unique undirected edges: {len(edges)}")
    print(f"Duplicate connections : {total_records - len(edges)}")

    G = construct_graph(node_count, edges)

    G = assign_weights(G)

    validation = validate_graph(G)

    print("\nFinal graph validation:")

    for key, value in validation.items():

        print(f"{key:30}: {value}")

    # Validate graph dimensions against the paper
    assert G.number_of_nodes() == EXPECTED_NODES, (
        "PGP node count does not match the paper."
    )

    assert G.number_of_edges() == EXPECTED_EDGES, (
        "PGP edge count does not match the paper."
    )

    assert nx.number_of_selfloops(G) == 0

    assert all(
        0.0 <= data["weight"] <= 0.1
        for _, _, data in G.edges(data=True)
    ), "Invalid PGP edge probability."

    save_outputs(G, validation)

    print("\n" + "=" * 55)
    print("PGP PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 55)

    print("\nGenerated files:")
    print(GRAPH_FILE)
    print(EDGE_FILE)
    print(REPORT_FILE)


if __name__ == "__main__":
    main()
