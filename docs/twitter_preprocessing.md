# Twitter preprocessing and validation

## Raw files

The project includes the Garimella iPhone/Samsung files:

- `data/raw/twitter/iphone_samsung_network_correlated.txt.gz`
- `data/raw/twitter/iphone_samsung_network_heterogeneous.txt.gz`
- `data/raw/twitter/side1_seeds.txt`
- `data/raw/twitter/side2_seeds.txt`

The correlated network has three tab-separated fields (`node1`, `node2`, `p`).
The heterogeneous network has four (`node1`, `node2`, `p_side1`, `p_side2`).
Node identifiers are preserved as strings.

## Generated outputs

Run from the project root:

```powershell
python -m src.preprocessing.preprocess_twitter
```

The script creates:

- `twitter_correlated_graph.pkl`, `twitter_correlated_edges_weighted.csv`, `twitter_correlated_validation.json`
- `twitter_heterogeneous_side1_graph.pkl`, `twitter_heterogeneous_side1_edges_weighted.csv`, `twitter_heterogeneous_side1_validation.json`
- `twitter_heterogeneous_side2_graph.pkl`, `twitter_heterogeneous_side2_edges_weighted.csv`, `twitter_heterogeneous_side2_validation.json`
- `twitter_seeds.json`

All CSVs use the common `source,target,weight` schema. All pickles are undirected
`networkx.Graph` instances with the IC probability stored in `weight`.

## Reciprocal-record policy

The raw data has 49,248 directed records and 1,140 reciprocal unordered pairs.
The IEED/IC implementation in this repository only accepts undirected graphs.
For each unordered pair and each probability side, preprocessing combines the
available directional records as:

`p_undirected = 1 - product(1 - p_direction)`

This is the probability of at least one successful transmission if the
observed directions are treated as independent opportunities. It is an explicit
symmetrization modelling assumption; it is not mathematically identical to a
directed IC process. The policy is written into each validation JSON. If the
source dataset's reciprocal rows are intended as duplicate representations of
one undirected edge rather than independent directional opportunities, this
aggregation must be revisited before claiming exact reproduction.

## Current validation results

For each of the three Twitter graph variants:

- 36,742 nodes
- 48,108 undirected edges
- 1 connected component
- 0 isolated nodes
- 0 self-loops
- all edge weights finite and in `[0, 1]`
- all 120 distinct seed usernames present

The two heterogeneous graphs have identical topology and differ only in the
selected side-specific probability column.

## Important comparison with the IEED paper

The IEED paper reports the TWT network as 6,986 nodes and 10,869 edges. The
raw files currently included in this project produce 36,742 nodes and 48,108
undirected edges under the preprocessing above. Therefore these files do not
currently reproduce the paper's reported TWT graph dimensions. Do not describe
the Twitter experiment as an exact numerical reproduction until the dataset
variant/filtering procedure is reconciled with the paper's source.

## Other dataset integration note

The PGP and URV processed CSVs use `destination` as their second-column header.
The common loader now accepts this existing alias as well as `target`.
DNC currently stores `interaction_count` and timestamps but has no IC probability
attribute. A scientifically justified conversion from DNC interaction counts
to IC probabilities is still required before DNC can be passed to the current
IC/IEED execution pipeline; no arbitrary normalization is applied here.
