import networkx as nx
import pytest

from src.preprocessing.preprocess_twitter import (
    _aggregate_undirected,
    _make_graph,
)
from rumor_minimization.graph.loader import load_edge_list


def test_reciprocal_probability_aggregation_uses_union_rule():
    records = [
        ("u", "v", 0.2),
        ("v", "u", 0.5),
    ]
    aggregated, reciprocal_count, directed_count = _aggregate_undirected(
        records, probability_count=1
    )
    assert aggregated[("u", "v")][0] == pytest.approx(0.6)
    assert reciprocal_count == 1
    assert directed_count == 2


def test_heterogeneous_probability_sides_remain_independent():
    records = [
        ("u", "v", 0.2, 0.7),
        ("v", "u", 0.5, 0.1),
    ]
    aggregated, _, _ = _aggregate_undirected(records, probability_count=2)
    assert aggregated[("u", "v")][0] == pytest.approx(0.6)
    assert aggregated[("u", "v")][1] == pytest.approx(0.73)


def test_make_graph_stores_selected_probability_as_weight():
    graph = _make_graph({("u", "v"): (0.3, 0.8)}, {"u", "v"}, 1)
    assert isinstance(graph, nx.Graph)
    assert graph["u"]["v"]["weight"] == pytest.approx(0.8)


def test_loader_accepts_destination_alias(tmp_path):
    csv_path = tmp_path / "pgp_style.csv"
    csv_path.write_text(
        "source,destination,weight\nA,B,0.25\n",
        encoding="utf-8",
    )
    graph = load_edge_list(csv_path)
    assert graph.has_edge("A", "B")
    assert graph["A"]["B"]["weight"] == pytest.approx(0.25)
