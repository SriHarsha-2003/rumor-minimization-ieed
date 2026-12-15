
from pathlib import Path
from collections import Counter
from html.parser import HTMLParser
from datetime import datetime, timezone
import csv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = PROJECT_ROOT / "data/raw/dnc/email-dnc.edges"
README_FILE = PROJECT_ROOT / "data/raw/dnc/readme.html"


def inspect_raw_file():

    print("\n========== DNC DATASET ANALYSIS ==========")

    interactions = []
    nodes = set()
    pair_counts = Counter()
    directed_pairs = set()
    undirected_pairs = set()
    self_loops = 0
    timestamps = []

    with open(DATA_FILE, "r", encoding="utf-8-sig") as file:

        reader = csv.reader(file)

        for row in reader:

            if len(row) != 3:
                continue

            source = int(row[0].strip())
            destination = int(row[1].strip())
            timestamp = int(row[2].strip())

            interactions.append((source, destination, timestamp))

            nodes.add(source)
            nodes.add(destination)

            directed_pairs.add((source, destination))

            if source == destination:
                self_loops += 1
                continue

            undirected_pair = tuple(sorted((source, destination)))

            undirected_pairs.add(undirected_pair)
            pair_counts[undirected_pair] += 1

            timestamps.append(timestamp)

    print("\n--- BASIC STATISTICS ---")
    print("Total interactions:", len(interactions))
    print("Unique nodes:", len(nodes))
    print("Unique directed pairs:", len(directed_pairs))
    print("Unique undirected pairs:", len(undirected_pairs))
    print("Self-loop interactions:", self_loops)

    print("\n--- INTERACTION FREQUENCY ---")

    print("Unique non-self-loop pairs:", len(pair_counts))

    if pair_counts:
        print("Minimum interactions per pair:", min(pair_counts.values()))
        print("Maximum interactions per pair:", max(pair_counts.values()))
        print("Average interactions per pair:",
              sum(pair_counts.values()) / len(pair_counts))

    print("\n--- TIMESTAMP INFORMATION ---")

    if timestamps:

        print("Minimum timestamp:", min(timestamps))
        print("Maximum timestamp:", max(timestamps))

        print("First interaction:",
              datetime.fromtimestamp(
                  min(timestamps), timezone.utc
              ))

        print("Last interaction:",
              datetime.fromtimestamp(
                  max(timestamps), timezone.utc
              ))

    print("\n--- FIRST 10 INTERACTIONS ---")

    for interaction in interactions[:10]:
        print(interaction)

    print("\n--- TOP 10 MOST FREQUENT PAIRS ---")

    for pair, count in pair_counts.most_common(10):
        print(pair, ":", count, "interactions")


def inspect_readme():

    print("\n========== DNC README ==========")

    if not README_FILE.exists():
        print("README not found.")
        return

    class TextExtractor(HTMLParser):

        def __init__(self):
            super().__init__()
            self.text = []

        def handle_data(self, data):

            text = data.strip()

            if text:
                self.text.append(text)

    parser = TextExtractor()

    with open(README_FILE, "r", encoding="utf-8") as file:
        parser.feed(file.read())

    for text in parser.text:
        print(text)


if __name__ == "__main__":

    inspect_raw_file()
    inspect_readme()

    print("\nDNC inspection completed.")
