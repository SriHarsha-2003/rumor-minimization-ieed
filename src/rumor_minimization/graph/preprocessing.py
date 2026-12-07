import math

import networkx as nx


def validate_graph(graph: nx.Graph) -> None:
    """Validate graph structure and propagation probabilities."""

    if not isinstance(graph, nx.Graph):
        raise TypeError("Expected a NetworkX graph.")

    if graph.is_directed():
        raise ValueError("The base implementation expects an undirected graph.")

    if graph.number_of_nodes() == 0:
        raise ValueError("Graph contains no nodes.")

    if graph.number_of_edges() == 0:
        raise ValueError("Graph contains no edges.")

    for source, target, attributes in graph.edges(data=True):
        if source == target:
            raise ValueError(f"Self-loop detected: {source}")

        if "weight" not in attributes:
            raise ValueError(f"Missing weight: {source}, {target}")

        try:
            weight = float(attributes["weight"])
        except (TypeError, ValueError):
            raise ValueError(f"Invalid weight: {source}, {target}")

        if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
            raise ValueError(
                f"Invalid propagation probability on edge "
                f"({source}, {target}): {weight}"
            )

        attributes["weight"] = weight
