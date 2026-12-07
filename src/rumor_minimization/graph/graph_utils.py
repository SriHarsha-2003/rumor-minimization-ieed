
import networkx as nx


def get_graph_statistics(graph: nx.Graph) -> dict:
    """Calculate basic network characteristics."""

    if graph.number_of_nodes() == 0:
        raise ValueError("Cannot inspect an empty graph.")

    degrees = [degree for _, degree in graph.degree()]

    return {
        "number_of_nodes": graph.number_of_nodes(),
        "number_of_edges": graph.number_of_edges(),
        "average_degree": sum(degrees) / len(degrees),
        "maximum_degree": max(degrees),
        "minimum_degree": min(degrees),
        "density": nx.density(graph),
        "average_clustering": nx.average_clustering(
            graph,
            weight=None
        ),
        "number_of_components": nx.number_connected_components(graph),
        "average_edge_weight": sum(
            data["weight"] for _, _, data in graph.edges(data=True)
        ) / graph.number_of_edges(),
    }


def print_graph_statistics(graph: nx.Graph) -> None:
    """Print graph characteristics."""

    statistics = get_graph_statistics(graph)

    print("\n========== GRAPH STATISTICS ==========")

    for name, value in statistics.items():
        print(f"{name}: {value}")

    print("======================================")
