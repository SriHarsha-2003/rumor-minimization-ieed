
import math

import networkx as nx
import numpy as np

from rumor_minimization.graph.preprocessing import validate_graph


def calculate_node_influence(graph: nx.Graph) -> dict:
    """Calculate node influence using Equation (3)."""

    influence = {}

    for node in graph.nodes:

        neighbours = list(graph.neighbors(node))
        degree = len(neighbours)

        if degree == 0:
            influence[node] = 0.0
            continue

        weights = np.array(
            [graph[node][neighbour]["weight"] for neighbour in neighbours],
            dtype=float
        )

        total_weight = float(weights.sum())

        if total_weight == 0:
            influence[node] = 0.0
            continue

        probabilities = weights / total_weight

        # Calculate the entropy of the normalized edge weights.
        nonzero = probabilities > 0
        entropy = -float(
            np.sum(probabilities[nonzero] * np.log(probabilities[nonzero]))
        )

        influence[node] = (total_weight / degree) * entropy

    return influence


def calculate_edge_blocking_efficiency(
    graph: nx.Graph,
    node_u,
    node_v
) -> float:
    """Calculate edge blocking efficiency using Equation (2)."""

    if not graph.has_edge(node_u, node_v):
        raise ValueError(f"Edge does not exist: {node_u}, {node_v}")

    edge_weight = graph[node_u][node_v]["weight"]

    common_neighbours = (
        set(graph.neighbors(node_u))
        & set(graph.neighbors(node_v))
    )

    alternative_path_probability = 1.0

    # Account for alternative paths through common neighbours.
    for neighbour in sorted(common_neighbours, key=str):

        weight_u = graph[node_u][neighbour]["weight"]
        weight_v = graph[neighbour][node_v]["weight"]

        alternative_path_probability *= (
            1.0 - weight_u * weight_v
        )

    return float(edge_weight * alternative_path_probability)


def calculate_feature_matrix(
    graph: nx.Graph
) -> tuple[list, np.ndarray]:
    """Construct the three-column edge feature matrix."""

    influence = calculate_node_influence(graph)

    edges = sorted(
        graph.edges(),
        key=lambda edge: (str(edge[0]), str(edge[1]))
    )

    features = []

    for node_u, node_v in edges:

        # Calculate endpoint influence and blocking efficiency.

        # Paper's feature order:
        # 1. Edge blocking efficiency
        # 2. Influence of right endpoint (v)
        # 3. Influence of left endpoint (u)

        efficiency = calculate_edge_blocking_efficiency(
            graph, node_u, node_v
        )

        features.append([
            efficiency,
            influence[node_v],
            influence[node_u]
        ])


    return edges, np.array(features, dtype=float)


def normalize_features(
    feature_matrix: np.ndarray
) -> np.ndarray:
    """Normalize feature columns using Equation (4)."""

    column_sums = feature_matrix.sum(axis=0)

    normalized = np.zeros_like(feature_matrix, dtype=float)

    # Normalize each feature column independently.
    for column in range(feature_matrix.shape[1]):

        if column_sums[column] > 0:
            normalized[:, column] = (
                feature_matrix[:, column] / column_sums[column]
            )

    return normalized


def calculate_entropy_weights(
    normalized_matrix: np.ndarray
) -> np.ndarray:
    """Calculate feature weights using Equations (6) and (7)."""

    number_of_edges = normalized_matrix.shape[0]

    if number_of_edges == 0:
        raise ValueError("Cannot calculate entropy without edges.")

    if number_of_edges == 1:
        return np.full(3, 1.0 / 3.0)

    entropies = []

    # Calculate normalized entropy for each feature.
    for column in range(normalized_matrix.shape[1]):

        probabilities = normalized_matrix[:, column]
        nonzero = probabilities > 0

        entropy = -float(
            np.sum(
                probabilities[nonzero] *
                np.log(probabilities[nonzero])
            )
        ) / math.log(number_of_edges)

        entropies.append(entropy)

    entropies = np.array(entropies)

    denominator = 3.0 - float(entropies.sum())

    if math.isclose(denominator, 0.0, abs_tol=1e-12):
        return np.full(3, 1.0 / 3.0)

    return (1.0 - entropies) / denominator


def calculate_edge_criticalities(
    graph: nx.Graph
) -> dict:
    """Calculate criticality of every edge using Equation (5)."""

    if graph.number_of_edges() == 0:
        return {}

    edges, feature_matrix = calculate_feature_matrix(graph)

    # Normalize features and calculate entropy weights.
    normalized_matrix = normalize_features(feature_matrix)

    alpha = calculate_entropy_weights(normalized_matrix)

    criticalities = normalized_matrix @ alpha

    return {
        edge: float(criticality)
        for edge, criticality in zip(edges, criticalities)
    }


def select_critical_edges(
    graph: nx.Graph,
    budget: int
) -> list[tuple]:
    """Select critical edges using the iterative IEED algorithm."""

    validate_graph(graph)

    if not isinstance(budget, int) or isinstance(budget, bool):
        raise TypeError("Edge budget must be an integer.")

    if budget < 0:
        raise ValueError("Edge budget cannot be negative.")

    if budget > graph.number_of_edges():
        raise ValueError("Edge budget exceeds the number of edges.")

    working_graph = graph.copy()

    selected_edges = []

    # Recalculate criticality after every edge removal.
    for _ in range(budget):

        criticalities = calculate_edge_criticalities(
            working_graph
        )

        if not criticalities:
            break

        # Select the edge with maximum criticality.
        selected_edge = min(
            criticalities,
            key=lambda edge: (
                -criticalities[edge],
                str(edge[0]),
                str(edge[1])
            )
        )

        selected_edges.append(selected_edge)

        # Remove the selected edge before the next iteration.
        working_graph.remove_edge(*selected_edge)

    return selected_edges
