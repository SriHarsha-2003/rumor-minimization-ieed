
import networkx as nx
import pytest

from rumor_minimization.graph.loader import load_edge_list
from rumor_minimization.graph.preprocessing import validate_graph
from rumor_minimization.graph.graph_utils import get_graph_statistics


def test_load_weighted_graph(tmp_path):
    """Test weighted CSV loading."""

    file_path = tmp_path / "network.csv"

    file_path.write_text(
        "source,target,weight\n"
        "A,B,0.4\n"
        "B,C,0.6\n",
        encoding="utf-8"
    )

    graph = load_edge_list(file_path)

    assert isinstance(graph, nx.Graph)
    assert graph.number_of_nodes() == 3
    assert graph.number_of_edges() == 2
    assert graph["A"]["B"]["weight"] == 0.4


def test_graph_is_undirected(tmp_path):
    """Test undirected edge representation."""

    file_path = tmp_path / "network.csv"

    file_path.write_text(
        "source,target,weight\n"
        "A,B,0.4\n",
        encoding="utf-8"
    )

    graph = load_edge_list(file_path)

    assert graph.has_edge("A", "B")
    assert graph.has_edge("B", "A")


def test_invalid_probability():
    """Test probability validation."""

    graph = nx.Graph()
    graph.add_edge("A", "B", weight=1.5)

    with pytest.raises(ValueError):
        validate_graph(graph)


def test_missing_weight():
    """Test missing edge weights."""

    graph = nx.Graph()
    graph.add_edge("A", "B")

    with pytest.raises(ValueError):
        validate_graph(graph)


def test_graph_statistics():
    """Test graph statistics."""

    graph = nx.Graph()
    graph.add_edge("A", "B", weight=0.4)
    graph.add_edge("B", "C", weight=0.6)

    statistics = get_graph_statistics(graph)

    assert statistics["number_of_nodes"] == 3
    assert statistics["number_of_edges"] == 2
    assert statistics["average_degree"] == pytest.approx(4 / 3)
    assert statistics["maximum_degree"] == 2
    assert statistics["average_edge_weight"] == pytest.approx(0.5)
