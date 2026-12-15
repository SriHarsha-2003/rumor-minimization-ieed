
import pandas as pd


RESULT_COLUMNS = [
    "experiment",
    "network",
    "method",
    "source_fraction",
    "block_fraction",
    "containment_factor",
]


def summarize_results(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate experimental results."""

    if results.empty:
        raise ValueError("No experimental results to summarize.")

    missing = [
        column for column in RESULT_COLUMNS
        if column not in results.columns
    ]

    if missing:
        raise ValueError(f"Missing result columns: {missing}")

    summary = (
        results.groupby(
            [
                "experiment",
                "network",
                "method",
                "source_fraction",
                "block_fraction",
            ],
            as_index=False
        )
        .agg(
            mean_containment_factor=("containment_factor", "mean"),
            std_containment_factor=("containment_factor", "std"),
            repetitions=("containment_factor", "count"),
        )
    )

    summary["std_containment_factor"] = (
        summary["std_containment_factor"].fillna(0.0)
    )

    return summary
