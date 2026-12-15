
from pathlib import Path
import gzip
import csv

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/raw/twitter"

network_file = DATA / "iphone_samsung_network_correlated.txt.gz"

network_col1 = set()
network_usernames = set()

with gzip.open(network_file, "rt", encoding="utf-8") as f:
    reader = csv.reader(f, delimiter="\t")

    for row in reader:
        if len(row) == 3:
            network_col1.add(row[0].strip())
            network_usernames.add(row[1].strip())

side1 = set(
    (DATA / "side1_seeds.txt").read_text(
        encoding="utf-8"
    ).splitlines()
)

side2 = set(
    (DATA / "side2_seeds.txt").read_text(
        encoding="utf-8"
    ).splitlines()
)

print("FIRST FIVE NETWORK RECORDS")

with gzip.open(network_file, "rt", encoding="utf-8") as f:
    for _ in range(5):
        print(repr(next(f)))

print("\nNETWORK STATISTICS")
print("Unique first-column values:", len(network_col1))
print("Unique usernames:", len(network_usernames))

for name, seeds in [
    ("SIDE 1", side1),
    ("SIDE 2", side2)
]:
    print("\n", name)
    print("Total seeds:", len(seeds))
    print("Username matches:", len(seeds & network_usernames))
    print("First-column matches:", len(seeds & network_col1))
    print("Unmatched usernames:",
          sorted(seeds - network_usernames))

print("\nSEED OVERLAP:", len(side1 & side2))

print("\nDEBUGGING COLUMN 1 MATCHES")

for name, seeds in [
    ("SIDE 1", side1),
    ("SIDE 2", side2)
]:
    matches = seeds & network_col1

    print(f"\n{name}")
    print("Number of matches:", len(matches))

    for item in sorted(matches)[:15]:
        print("Matched value:", repr(item))

print("\nSAMPLE COLUMN 1 VALUES:")
for item in list(network_col1)[:10]:
    print(repr(item))

print("TOTAL DISTINCT SEEDS:", len(side1 | side2))
