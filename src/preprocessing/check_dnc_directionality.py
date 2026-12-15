
from pathlib import Path
import csv
import networkx as nx

ROOT = Path(__file__).resolve().parents[2]
FILE = ROOT / "data/raw/dnc/email-dnc.edges"

D = nx.DiGraph()

with open(FILE, encoding="utf-8-sig") as f:
    reader = csv.reader(f)

    for row in reader:
        if len(row) != 3:
            continue

        u, v, timestamp = map(int, row)

        if u != v:
            D.add_edge(u, v)

# Preserve all declared nodes
D.add_nodes_from(range(1, 2030))

U = D.to_undirected()

print("=" * 55)
print("DNC DIRECTIONALITY ANALYSIS")
print("=" * 55)

print("\nDIRECTED GRAPH")
print("Nodes:", D.number_of_nodes())
print("Edges:", D.number_of_edges())
print("Average clustering:", nx.average_clustering(D))

print("\nUNDIRECTED GRAPH")
print("Nodes:", U.number_of_nodes())
print("Edges:", U.number_of_edges())
print("Average clustering:", nx.average_clustering(U))

print("\nDIRECTED TRANSITIVITY")
print(nx.transitivity(D))

print("\nUNDIRECTED TRANSITIVITY")
print(nx.transitivity(U))

print("\nMutual directed edges:", sum(
    1 for u, v in D.edges() if D.has_edge(v, u)
) // 2)

print("\nAnalysis completed.")
