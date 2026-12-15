
from pathlib import Path
import gzip
import csv
from collections import Counter

ROOT = Path(__file__).resolve().parents[2]
TWITTER_DIR = ROOT / "data/raw/twitter"


def inspect_file(filename):

    path = TWITTER_DIR / filename

    print("\n" + "=" * 65)
    print("FILE:", filename)
    print("=" * 65)

    column_counts = Counter()
    unique_values = [set() for _ in range(10)]
    first_rows = []
    total_rows = 0

    with gzip.open(path, "rt", encoding="utf-8",
                   errors="replace") as f:

        reader = csv.reader(f, delimiter="\t")

        for row in reader:

            if not row or not any(x.strip() for x in row):
                continue

            total_rows += 1

            column_counts[len(row)] += 1

            if len(first_rows) < 15:
                first_rows.append(row)

            for i, value in enumerate(row):
                if i < 10:
                    unique_values[i].add(value.strip())

    print("\nTotal records:", total_rows)

    print("\nColumn-count distribution:")

    for columns, count in sorted(column_counts.items()):
        print(f"{columns} columns: {count} records")

    print("\nFirst 15 records:")

    for row in first_rows:
        print(row)

    print("\nColumn-wise unique values:")

    for i, values in enumerate(unique_values):

        if values:
            print(
                f"Column {i+1}: "
                f"{len(values)} unique values"
            )

            print("Sample:", list(values)[:10])


def main():

    inspect_file("iphone_samsung_network_heterogeneous.txt.gz")
    inspect_file("iphone_samsung_network_correlated.txt.gz")

    print("\nTwitter format investigation completed.")


if __name__ == "__main__":
    main()
