
import gzip
import csv
from pathlib import Path

NETWORK = Path(
    "data/raw/twitter/iphone_samsung_network_correlated.txt.gz"
)

SEED_FILES = {
    "SIDE 1": Path("data/raw/twitter/side1_seeds.txt"),
    "SIDE 2": Path("data/raw/twitter/side2_seeds.txt"),
}


def main():
    col1, col2 = set(), set()

    with gzip.open(NETWORK, "rt", encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) == 3:
                col1.add(row[0].strip().lower())
                col2.add(row[1].strip().lower())

    print("NETWORK IDENTIFIERS")
    print("Column 1:", len(col1))
    print("Column 2:", len(col2))

    for side, path in SEED_FILES.items():
        seeds = {
            x.strip().lower()
            for x in path.read_text(encoding="utf-8-sig").splitlines()
            if x.strip()
        }

        in_col1 = seeds & col1
        in_col2 = seeds & col2
        in_both = in_col1 & in_col2
        in_either = in_col1 | in_col2

        print("\n" + "=" * 45)
        print(side)
        print("=" * 45)

        print("Total seeds:", len(seeds))
        print("Column 1 matches:", len(in_col1))
        print("Column 2 matches:", len(in_col2))
        print("Matches in both:", len(in_both))
        print("Matches in either:", len(in_either))
        print("Absent from both:", len(seeds - in_either))

        print("\nAbsent usernames:")
        print(sorted(seeds - in_either))


if __name__ == "__main__":
    main()
