from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import networkx as nx
import numpy as np


BASELINE_METHODS = [
    "RNDM",
    "HWGT",
    "BTWN",
    "WBET",
    "HDEG",
    "WDEG",
    "PGRK",
    "BPM",
]


def _edge_key(edge):
    """Create a deterministic undirected edge key."""
    return tuple(sorted(edge, key=str))


from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def _calculate_contamination_scipy(
    live_edges,
    u_idx,
    v_idx,
    number_of_nodes,
):
    """Calculate contamination using SciPy connected components."""

    if len(live_edges) == 0:
        return 1.0

    rows = np.concatenate((
        u_idx[live_edges],
        v_idx[live_edges],
    ))

    cols = np.concatenate((
        v_idx[live_edges],
        u_idx[live_edges],
    ))

    adjacency = coo_matrix(
        (
            np.ones(len(rows), dtype=np.uint8),
            (rows, cols),
        ),
        shape=(number_of_nodes, number_of_nodes),
    ).tocsr()

    number_of_components, labels = connected_components(
        adjacency,
        directed=False,
        return_labels=True,
    )

    component_sizes = np.bincount(
        labels,
        minlength=number_of_components,
    )

    return float(
        np.sum(component_sizes.astype(np.float64) ** 2)
        / number_of_nodes
    )


def select_bpm_edges(
    graph: nx.Graph,
    budget: int,
    samples: int = 10_000,
    seed: int = 42,
    sample_chunk_size: int = 128,
) -> list:
    """Greedy BPM using one reusable bank of live-edge samples.

    For each iteration, compute phi for every current sampled live-edge graph.
    Candidate e is scored by averaging phi over samples where e is absent.
    Once e is selected, clear its occupancy bit in every sample; this is
    equivalent to deleting e from every sampled graph and avoids resampling.

    SciPy's sparse connected-components routine avoids constructing a
    NetworkX graph for every sample.

    Candidates with zero absent samples in the finite bank are skipped for
    that iteration; if every remaining candidate is unestimable, a RuntimeError
    requests a larger sample bank rather than assigning an arbitrary score.
    """
    if graph.is_directed():
        raise ValueError("BPM expects an undirected graph.")
    if samples < 1:
        raise ValueError("BPM samples must be positive.")
    if sample_chunk_size < 1:
        raise ValueError("sample_chunk_size must be positive.")
    if budget < 0 or budget > graph.number_of_edges():
        raise ValueError("Invalid BPM edge budget.")
    if graph.number_of_nodes() == 0:
        if budget == 0:
            return []
        raise ValueError("BPM requires a non-empty graph.")

    nodes = list(graph.nodes())
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    edges = sorted(graph.edges(), key=lambda e: (str(e[0]), str(e[1])))
    m = len(edges)
    n = len(nodes)
    if budget == 0:
        return []

    u_idx = np.fromiter((node_to_idx[u] for u, _ in edges), dtype=np.int32, count=m)
    v_idx = np.fromiter((node_to_idx[v] for _, v in edges), dtype=np.int32, count=m)
    probabilities = np.fromiter(
        (float(graph[u][v]["weight"]) for u, v in edges),
        dtype=np.float64,
        count=m,
    )
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Every BPM edge weight must be a finite probability in [0, 1].")

    # Packed occupancy uses about M*E/8 bytes rather than M*E bytes.
    # Generate in chunks to avoid a large temporary float matrix.
    packed = np.empty((samples, (m + 7) // 8), dtype=np.uint8)
    rng = np.random.default_rng(seed)
    for start in range(0, samples, sample_chunk_size):
        stop = min(samples, start + sample_chunk_size)
        draws = rng.random((stop - start, m)) < probabilities
        packed[start:stop] = np.packbits(draws, axis=1, bitorder="little")

    selected: list[tuple] = []
    active_candidate = np.ones(m, dtype=bool)

    for _ in range(budget):
        # phi[s] = sum_C |C|^2 / |V| for the current sampled graph.
        # Calculate contamination using SciPy sparse connected components.
        phi = np.empty(samples, dtype=np.float64)

        for sample_idx in range(samples):

            occupied = np.unpackbits(
                packed[sample_idx],
                bitorder="little",
                count=m
            ).astype(bool, copy=False)

            live = np.flatnonzero(occupied)

            if len(live) == 0:
                # All nodes are isolated.
                phi[sample_idx] = 1.0
                continue

            # Construct a sparse, undirected adjacency matrix.
            rows = np.concatenate((
                u_idx[live],
                v_idx[live]
            ))

            cols = np.concatenate((
                v_idx[live],
                u_idx[live]
            ))

            adjacency = coo_matrix(
                (
                    np.ones(len(rows), dtype=np.uint8),
                    (rows, cols)
                ),
                shape=(n, n)
            ).tocsr()

            # Calculate connected components without NetworkX graph objects.
            number_of_components, labels = connected_components(
                adjacency,
                directed=False,
                return_labels=True
            )

            component_sizes = np.bincount(
                labels,
                minlength=number_of_components
            )

            phi[sample_idx] = _calculate_contamination_scipy(
                live,
                u_idx,
                v_idx,
                n,
            )


        # Conditional means: mean phi over samples where candidate edge is absent.
        best_idx = -1
        best_score = np.inf
        best_tie = None
        for edge_idx in np.flatnonzero(active_candidate):
            byte_idx = edge_idx // 8
            bit_mask = np.uint8(1 << (edge_idx % 8))
            occupied = (packed[:, byte_idx] & bit_mask) != 0
            absent = ~occupied
            absent_count = int(np.count_nonzero(absent))
            if absent_count == 0:
                # The finite sample bank cannot estimate this conditional mean.
                # Exclude it for this iteration rather than inventing a score.
                continue
            score = float(phi[absent].mean())
            tie = (str(edges[edge_idx][0]), str(edges[edge_idx][1]))
            if score < best_score or (score == best_score and (best_tie is None or tie < best_tie)):
                best_idx = int(edge_idx)
                best_score = score
                best_tie = tie

        if best_idx < 0:
            raise RuntimeError(
                "No remaining edge has any sampled live-edge realization "
                "in which it is absent. Increase BPM samples."
            )

        selected.append(edges[best_idx])
        active_candidate[best_idx] = False

        # Delete the selected edge from every reusable sampled graph.
        byte_idx = best_idx // 8
        bit_mask = np.uint8(0xFF ^ (1 << (best_idx % 8)))
        packed[:, byte_idx] &= bit_mask

    return selected

# def _percolation_scores(
#     graph: nx.Graph,
#     samples: int,
#     seed: int
# ) -> dict:
#     """Estimate edge importance using percolation bridge frequency."""

#     rng = np.random.default_rng(seed)

#     scores = {edge: 0.0 for edge in map(_edge_key, graph.edges())}

#     # Sample live-edge graphs using the IC propagation probabilities.
#     for _ in range(samples):

#         live_graph = nx.Graph()
#         live_graph.add_nodes_from(graph.nodes())

#         for u, v, data in graph.edges(data=True):
#             if rng.random() < data["weight"]:
#                 live_graph.add_edge(u, v)

#         # Count edges that act as bridges in sampled live-edge graphs.
#         for u, v in nx.bridges(live_graph):
#             scores[_edge_key((u, v))] += 1.0

#     return {
#         edge: score / samples
#         for edge, score in scores.items()
#     }


def rank_edges(
    graph: nx.Graph,
    method: str,
    seed: int = 42,
    percolation_samples: int = 100
) -> list:
    """Rank edges according to a baseline method."""

    if graph.is_directed():
        raise ValueError("Baseline methods expect an undirected graph.")

    if graph.number_of_edges() == 0:
        raise ValueError("Graph contains no edges.")

    method = method.upper()

    edges = sorted(
        graph.edges(),
        key=lambda edge: (str(edge[0]), str(edge[1]))
    )

    scores = {}

    if method == "RNDM":

        # Generate a reproducible random edge ordering.
        rng = np.random.default_rng(seed)
        indices = rng.permutation(len(edges))

        return [edges[index] for index in indices]

    elif method == "HWGT":

        scores = {
            _edge_key((u, v)): data["weight"]
            for u, v, data in graph.edges(data=True)
        }

    elif method == "BTWN":

        scores = nx.edge_betweenness_centrality(
            graph,
            normalized=True,
            weight=None
        )

        scores = {
            _edge_key(edge): value
            for edge, value in scores.items()
        }

    elif method == "WBET":

        # Convert propagation probability into path distance.
        weighted_graph = graph.copy()

        for u, v, data in weighted_graph.edges(data=True):
            data["distance"] = max(
                1.0 - data["weight"],
                1e-12
            )

        scores = nx.edge_betweenness_centrality(
            weighted_graph,
            normalized=True,
            weight="distance"
        )

        scores = {
            _edge_key(edge): value
            for edge, value in scores.items()
        }

    elif method == "HDEG":

        degree = dict(graph.degree())

        scores = {
            _edge_key((u, v)): degree[u] + degree[v]
            for u, v in edges
        }

    elif method == "WDEG":

        strength = {
            node: sum(
                data["weight"]
                for _, _, data in graph.edges(node, data=True)
            )
            for node in graph.nodes()
        }

        scores = {
            _edge_key((u, v)): strength[u] + strength[v]
            for u, v in edges
        }

    elif method == "PGRK":

        pagerank = nx.pagerank(
            graph,
            weight="weight"
        )

        scores = {
            _edge_key((u, v)): pagerank[u] + pagerank[v]
            for u, v in edges
        }

    elif method == "BPM":
        raise ValueError(
            "BPM is an iterative selection algorithm. "
            "Use select_bpm_edges(graph, budget, samples, seed)."
        )

    else:
        raise ValueError(f"Unknown baseline method: {method}")

    # Return edges in descending score order with deterministic tie-breaking.
    return sorted(
        edges,
        key=lambda edge: (
            -scores[_edge_key(edge)],
            str(edge[0]),
            str(edge[1])
        )
    )
