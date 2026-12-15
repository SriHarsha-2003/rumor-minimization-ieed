
from pathlib import Path
import gzip
import csv
import networkx as nx
from collections import Counter


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/raw/twitter"

FILES = {
    "correlated": (
        "iphone_samsung_network_correlated.txt.gz", 1
    ),
    "heterogeneous": (
        "iphone_samsung_network_heterogeneous.txt.gz", 2
    )
}


def inspect_graph(name, filename, probability_columns):

    path = DATA_DIR / filename

    G = nx.Graph()

    directed_pairs = set()
    undirected_pairs = set()

    exact_duplicates = 0
    reverse_duplicates = 0
    invalid_records = 0

    probability_values = [[] for _ in range(probability_columns)]

    with gzip.open(path, "rt", encoding="utf-8") as f:

        reader = csv.reader(f, delimiter="\t")

        for row in reader:

            if len(row) != 2 + probability_columns:
                invalid_records += 1
                continue

            u = row[0].strip()
            v = row[1].strip()

            try:
                probabilities = [
                    float(x) for x in row[2:]
                ]
            except ValueError:
                invalid_records += 1
                continue

            if any(not 0 <= p <= 1 for p in probabilities):
                raise ValueError(f"Invalid probability: {probabilities}")

            if u == v:
                raise ValueError(f"Self-loop detected: {u}")

            directed_pair = (u, v)
            undirected_pair = frozenset((u, v))

            if directed_pair in directed_pairs:
                exact_duplicates += 1

            elif (v, u) in directed_pairs:
                reverse_duplicates += 1

            directed_pairs.add(directed_pair)
            undirected_pairs.add(undirected_pair)

            for i, p in enumerate(probabilities):
                probability_values[i].append(p)

            # For topology diagnostics only.
            # Do not overwrite or aggregate probability attributes.
            G.add_edge(u, v)

    components = sorted(
        nx.connected_components(G),
        key=len,
        reverse=True
    )

    LCC = G.subgraph(components[0]).copy()

    print("\n" + "=" * 65)
    print(name.upper(), "TWITTER NETWORK")
    print("=" * 65)

    print("\nFULL NETWORK")

    print("Nodes:", G.number_of_nodes())
    print("Unique directed pairs:", len(directed_pairs))
    print("Unique undirected pairs:", len(undirected_pairs))
    print("Exact duplicate records:", exact_duplicates)
    print("Reverse-direction records:", reverse_duplicates)
    print("Invalid records:", invalid_records)

    print("Connected components:", len(components))

    print("\nLARGEST CONNECTED COMPONENT")

    print("Nodes:", LCC.number_of_nodes())
    print("Edges:", LCC.number_of_edges())

    print("Average degree:",
          2 * LCC.number_of_edges() / LCC.number_of_nodes())

    print("Maximum degree:",
          max(dict(LCC.degree()).values()))

    print("Approximate diameter:",
      nx.approximation.diameter(LCC))

    print("Average clustering:",
      nx.average_clustering(LCC))

    print("\nTOP 10 COMPONENT SIZES")

    for i, component in enumerate(components[:10], 1):
        print(f"Component {i}: {len(component)} nodes")

    print("\nPROBABILITY COLUMN STATISTICS")

    for i, values in enumerate(probability_values):

        print(f"\nProbability column {i + 1}")
        print("Records:", len(values))
        print("Minimum:", min(values))
        print("Maximum:", max(values))
        print("Mean:", sum(values) / len(values))


def main():

    for name, (filename, columns) in FILES.items():

        inspect_graph(name, filename, columns)

    print("\nTwitter component investigation completed.")


if __name__ == "__main__":
    main()
