
from pathlib import Path

import networkx as nx
import pandas as pd

from .preprocessing import validate_graph



def load_edge_list(
    file_path: str | Path,
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str = "weight",
) -> nx.Graph:
    """Load a weighted undirected graph from CSV."""

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    # Inspect CSV headers before loading the complete dataset.
    columns = pd.read_csv(file_path, nrows=0).columns.tolist()

    # Support both target and destination column conventions.
    if target_col not in columns:
        if target_col == "target" and "destination" in columns:
            target_col = "destination"
        else:
            raise ValueError(
                f"Missing target column '{target_col}'. "
                f"Available columns: {columns}"
            )

    required_columns = [source_col, target_col, weight_col]

    missing = [
        column for column in required_columns
        if column not in columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    dataframe = pd.read_csv(
        file_path,
        dtype={
            source_col: str,
            target_col: str
        }
    )

    if dataframe.empty:
        raise ValueError("Dataset contains no edges.")

    graph = nx.Graph()

    for row_number, row in dataframe.iterrows():

        source = row[source_col]
        target = row[target_col]
        weight = row[weight_col]

        if pd.isna(source) or pd.isna(target) or pd.isna(weight):
            raise ValueError(
                f"Missing value at CSV row {row_number + 2}"
            )

        source = source.strip()
        target = target.strip()

        if not source or not target:
            raise ValueError(
                f"Empty node identifier at row {row_number + 2}"
            )

        try:
            weight = float(weight)
        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid weight at CSV row {row_number + 2}"
            )

        if not 0 <= weight <= 1:
            raise ValueError(
                f"Invalid probability at row {row_number + 2}: {weight}"
            )

        if graph.has_edge(source, target):
            raise ValueError(
                f"Duplicate undirected edge at row {row_number + 2}: "
                f"{source}, {target}"
            )

        graph.add_edge(source, target, weight=weight)

    validate_graph(graph)

    return graph
