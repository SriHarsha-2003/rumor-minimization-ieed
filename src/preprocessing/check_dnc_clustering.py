
from pathlib import Path
import pickle
import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_FILE = PROJECT_ROOT / "data/processed/dnc_graph.pkl"

with open(GRAPH_FILE, "rb") as f:
    G = pickle.load(f)

# Largest connected component
largest_nodes = max(
    nx.connected_components(G),
    key=len
)

largest = G.subgraph(largest_nodes).copy()

# Graph without isolated vertices
non_isolated = G.subgraph(
    [n for n in G.nodes() if G.degree(n) > 0]
).copy()

print("=" * 55)
print("DNC CLUSTERING DIAGNOSTICS")
print("=" * 55)

print("\n1. Complete graph")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())
print("Average clustering:", nx.average_clustering(G))
print("Global transitivity:", nx.transitivity(G))

print("\n2. Largest connected component")
print("Nodes:", largest.number_of_nodes())
print("Edges:", largest.number_of_edges())
print("Average clustering:", nx.average_clustering(largest))
print("Global transitivity:", nx.transitivity(largest))

print("\n3. Graph without isolated vertices")
print("Nodes:", non_isolated.number_of_nodes())
print("Edges:", non_isolated.number_of_edges())
print("Average clustering:", nx.average_clustering(non_isolated))
print("Global transitivity:", nx.transitivity(non_isolated))

print("\n4. Weighted clustering")
print(
    "Complete graph:",
    nx.average_clustering(G, weight="interaction_count")
)

print(
    "Largest component:",
    nx.average_clustering(largest, weight="interaction_count")
)

print("\nDiagnostics completed.")
