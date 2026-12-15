
from pathlib import Path
import csv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FILE = PROJECT_ROOT / "data/raw/dnc/email-dnc.edges"

nodes = set()
self_loop_pairs = set()
timestamps = []

with open(FILE, encoding="utf-8-sig") as f:

    reader = csv.reader(f)

    for row in reader:

        if len(row) != 3:
            continue

        u, v, timestamp = map(int, row)

        nodes.update([u, v])
        timestamps.append(timestamp)

        if u == v:
            self_loop_pairs.add(u)

print("DNC NODE INVESTIGATION")
print("----------------------")

print("Unique observed nodes:", len(nodes))
print("Minimum node ID:", min(nodes))
print("Maximum node ID:", max(nodes))

expected_nodes = set(range(1, 2030))

missing_nodes = expected_nodes - nodes

print("Missing IDs in range 1-2029:", len(missing_nodes))
print("Missing node IDs:", sorted(missing_nodes))

print("Distinct self-loop nodes:", len(self_loop_pairs))
print("Self-loop node IDs:", sorted(self_loop_pairs))
