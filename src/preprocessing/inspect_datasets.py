
from pathlib import Path
import csv
import gzip

DATA = Path("data/raw")


def inspect_edges(name, edges):
    """Inspect directed and undirected edge records."""
    directed = set(edges)
    undirected = {tuple(sorted(edge)) for edge in directed}

    nodes = set()
    for u, v in edges:
        nodes.add(u)
        nodes.add(v)

    self_loops = sum(1 for u, v in edges if u == v)

    print(f"\n--- {name} ---")
    print(f"Total edge records : {len(edges):,}")
    print(f"Unique directed    : {len(directed):,}")
    print(f"Unique undirected  : {len(undirected):,}")
    print(f"Unique nodes       : {len(nodes):,}")
    print(f"Self-loops         : {self_loops:,}")
    print(f"Duplicate records  : {len(edges) - len(directed):,}")


def inspect_dnc():
    path = DATA / "dnc" / "email-dnc.edges"
    edges = []

    with open(path, encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2:
                edges.append((row[0].strip(), row[1].strip()))

    inspect_edges("DNC", edges)


def inspect_urv():
    path = DATA / "urv" / "email.txt"
    edges = []

    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                edges.append((parts[0], parts[1]))

    inspect_edges("URV", edges)


def inspect_pgp():
    path = DATA / "pgp" / "PGPgiantcompo.net"
    edges = []
    vertex_count = 0

    with open(path, encoding="utf-8") as f:
        section = None

        for line in f:
            line = line.strip()

            if not line:
                continue

            if line.lower().startswith("*vertices"):
                vertex_count = int(line.split()[1])
                section = "vertices"
                continue

            if line.lower().startswith("*arcs"):
                section = "edges"
                continue

            if line.lower().startswith("*edges"):
                section = "edges"
                continue

            if section == "edges" and not line.startswith("*"):
                parts = line.split()
                if len(parts) >= 2:
                    edges.append((parts[0], parts[1]))

    print(f"\nDeclared PGP vertices: {vertex_count:,}")
    inspect_edges("PGP", edges)


def inspect_twitter_file(filename):
    path = DATA / "twitter" / filename
    edges = []
    probability_rows = []

    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.split()

            if len(parts) >= 2:
                edges.append((parts[0], parts[1]))

                if len(parts) >= 3:
                    probability_rows.append(parts[2:])

    inspect_edges(filename, edges)

    if probability_rows:
        print("Probability columns:", len(probability_rows[0]))

        for i in range(len(probability_rows[0])):
            values = [float(row[i]) for row in probability_rows]
            print(
                f"Probability {i + 1}: "
                f"min={min(values):.8g}, "
                f"max={max(values):.8g}"
            )


def inspect_seeds(filename):
    path = DATA / "twitter" / filename

    with open(path, encoding="utf-8") as f:
        seeds = [line.strip() for line in f if line.strip()]

    print(f"{filename}: {len(seeds)} seed entries")


if __name__ == "__main__":

    print("=" * 55)
    print("RUMOUR MINIMIZATION - DATASET INSPECTION")
    print("=" * 55)

    inspect_dnc()
    inspect_urv()
    inspect_pgp()

    inspect_twitter_file(
        "iphone_samsung_network_correlated.txt.gz"
    )

    inspect_twitter_file(
        "iphone_samsung_network_heterogeneous.txt.gz"
    )

    print("\n--- TWITTER SEED FILES ---")

    inspect_seeds("side1_seeds.txt")
    inspect_seeds("side2_seeds.txt")

    print("\nDataset inspection completed.")
