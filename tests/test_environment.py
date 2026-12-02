
import networkx as nx
import numpy as np
import pandas as pd


def test_environment():

    graph = nx.DiGraph()

    graph.add_edge(1, 2)
    graph.add_edge(2, 3)

    assert graph.number_of_nodes() == 3
    assert graph.number_of_edges() == 2

    values = np.array([1, 2, 3])

    assert values.mean() == 2

    dataframe = pd.DataFrame({"value": values})

    assert len(dataframe) == 3
