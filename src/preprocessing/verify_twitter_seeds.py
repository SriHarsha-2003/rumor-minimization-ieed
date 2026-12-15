
from pathlib import Path
import gzip
import csv

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data/raw/twitter"

# Extract original identifiers from both network columns
column1 = set()
column2 = set()

network_file = DATA_DIR / "iphone_samsung_network_correlated.txt.gz"

with gzip.open(network_file, "rt", encoding="utf-8") as f:
    reader = csv.reader(f, delimiter="\t")

    for row in reader:
        if len(row) == 3:
            column1.add(row[0].strip())
            column2.add(row[1].strip())


def verify_seed_file(filename):

    path = DATA_DIR / filename

    seeds = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    unique_seeds = set(seeds)

    match_col1 = unique_seeds & column1
    match_col2 = unique_seeds & column2

    both_columns = unique_seeds & column1 & column2

    only_column1 = (unique_seeds & column1) - column2
    only_column2 = (unique_seeds & column2) - column1

    print("Present in BOTH columns:", len(both_columns))
    print("Exclusive to column 1:", len(only_column1))
    print("Exclusive to column 2:", len(only_column2))

    print("\n" + "=" * 55)
    print(filename)
    print("=" * 55)

    print("Total entries:", len(seeds))
    print("Unique usernames:", len(unique_seeds))
    print("Duplicate entries:", len(seeds) - len(unique_seeds))

    print("Matches in column 1:", len(match_col1))
    print("Matches in column 2:", len(match_col2))

    print("Unmatched usernames:",
          sorted(unique_seeds - column1 - column2))

    print("Sample usernames:", seeds[:10])


print("NETWORK STATISTICS")
print("Column 1:", len(column1))
print("Column 2:", len(column2))

verify_seed_file("side1_seeds.txt")
verify_seed_file("side2_seeds.txt")

side1 = set(
    (DATA_DIR / "side1_seeds.txt")
    .read_text(encoding="utf-8").splitlines()
)

side2 = set(
    (DATA_DIR / "side2_seeds.txt")
    .read_text(encoding="utf-8").splitlines()
)

print("\nSEED SET RELATIONSHIP")
print("Side 1 unique:", len(side1))
print("Side 2 unique:", len(side2))
print("Common usernames:", len(side1 & side2))
print("Total distinct usernames:", len(side1 | side2))

print("\nCORRECTED SEED VERIFICATION COMPLETED")
