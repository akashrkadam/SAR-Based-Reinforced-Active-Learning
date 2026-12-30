
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt



# CONFIGURATION


PROJECT_ROOT = Path.cwd()

FEATURE_ROOT = PROJECT_ROOT / "outputs" / "ral" / "features"
DIVERSITY_ROOT = PROJECT_ROOT / "outputs" / "ral" / "diversity"

OUTPUT_ROOT = DIVERSITY_ROOT / "analysis"
PLOT_ROOT = OUTPUT_ROOT / "plots"

MODELS = ["custom_cnn", "resnet18"]
SPLITS = ["seed", "agent"]

TOP_K = 20

METRIC_COLUMNS = {
    "Histogram EMD": "histogram_emd_mean_k_seed",
    "MS-SSIM": "msssim_mean_k_seed",
    "Custom CNN Cosine": "custom_cnn_cosine_mean_k_seed",
    "ResNet-18 Cosine": "resnet18_cosine_mean_k_seed"
}



# DIRECTORY SETUP


def create_directories():

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    PLOT_ROOT.mkdir(parents=True, exist_ok=True)



# LOAD DIVERSITY SCORES


def load_diversity_scores():

    path = DIVERSITY_ROOT / "agent_diversity_scores.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)

    required_columns = [
        "image_id",
        "mmsi",
        *METRIC_COLUMNS.values()
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns in diversity CSV: {missing}"
        )

    if df["image_id"].duplicated().any():
        raise ValueError("Duplicate Agent image IDs detected.")

    if len(df) != 412:
        print(
            f"WARNING: Expected 412 Agent records, "
            f"found {len(df)}."
        )

    for column in METRIC_COLUMNS.values():

        if not np.isfinite(df[column].to_numpy()).all():
            raise ValueError(
                f"Non-finite values detected in {column}."
            )

    print("\nDiversity scores loaded successfully.")
    print(f"Agent samples: {len(df)}")

    return df



# SCORE DISTRIBUTION PLOTS


def plot_score_distributions(df):

    print("\nGenerating diversity distribution plots...")

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 9)
    )

    axes = axes.flatten()

    for ax, (metric_name, column) in zip(
        axes,
        METRIC_COLUMNS.items()
    ):

        values = df[column].to_numpy()

        ax.hist(
            values,
            bins=30,
            edgecolor="black"
        )

        ax.set_title(metric_name)
        ax.set_xlabel("Mean distance to 5 nearest Seed images")
        ax.set_ylabel("Number of Agent images")
        ax.grid(alpha=0.25)

        ax.axvline(
            values.mean(),
            linestyle="--",
            label=f"Mean = {values.mean():.4f}"
        )

        ax.legend()

    fig.suptitle(
        "Agent Pool Diversity Score Distributions",
        fontsize=15
    )

    fig.tight_layout()

    output_path = PLOT_ROOT / "diversity_distributions.png"

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output_path}")



# SPEARMAN CORRELATION ANALYSIS


def calculate_correlations(df):

    print("\nCalculating Spearman rank correlations...")

    metric_data = df[
        list(METRIC_COLUMNS.values())
    ].copy()

    correlation = metric_data.corr(method="spearman")

    correlation.index = METRIC_COLUMNS.keys()
    correlation.columns = METRIC_COLUMNS.keys()

    correlation.to_csv(
        OUTPUT_ROOT / "spearman_correlation.csv"
    )

    # Correlation heatmap using matplotlib.
    fig, ax = plt.subplots(figsize=(9, 7))

    matrix = correlation.to_numpy()

    image = ax.imshow(
        matrix,
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    ax.set_xticks(range(len(correlation.columns)))
    ax.set_yticks(range(len(correlation.index)))

    ax.set_xticklabels(
        correlation.columns,
        rotation=35,
        ha="right"
    )

    ax.set_yticklabels(correlation.index)

    for i in range(matrix.shape[0]):

        for j in range(matrix.shape[1]):

            ax.text(
                j,
                i,
                f"{matrix[i, j]:.3f}",
                ha="center",
                va="center"
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Spearman correlation"
    )

    ax.set_title(
        "Spearman Correlation Between Diversity Metrics"
    )

    fig.tight_layout()

    output_path = PLOT_ROOT / "spearman_correlation.png"

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nSpearman correlation matrix:")
    print(correlation.round(4))

    return correlation



# TOP-K DIVERSITY CANDIDATES


def extract_top_candidates(df):

    print(f"\nExtracting top {TOP_K} candidates per metric...")

    rankings = []

    for metric_name, column in METRIC_COLUMNS.items():

        ranked = df.sort_values(
            by=column,
            ascending=False
        ).head(TOP_K).copy()

        ranked["metric"] = metric_name
        ranked["rank"] = range(1, len(ranked) + 1)

        ranked["diversity_score"] = ranked[column]

        rankings.append(
            ranked[
                [
                    "metric",
                    "rank",
                    "image_id",
                    "mmsi",
                    "diversity_score"
                ]
            ]
        )

        print(f"{metric_name}:")
        print(
            ranked[
                ["image_id", column]
            ].head(5).to_string(index=False)
        )

    top_candidates = pd.concat(
        rankings,
        ignore_index=True
    )

    output_path = OUTPUT_ROOT / "top20_candidates.csv"

    top_candidates.to_csv(
        output_path,
        index=False
    )

    print(f"\nSaved: {output_path}")

    return top_candidates



# TOP-K OVERLAP ANALYSIS


def calculate_top_k_overlap(top_candidates):

    print("\nCalculating top-candidate overlap...")

    top_sets = {}

    for metric_name in METRIC_COLUMNS:

        selected = top_candidates[
            top_candidates["metric"] == metric_name
        ]

        top_sets[metric_name] = set(
            selected["image_id"].astype(str)
        )

    metric_names = list(top_sets.keys())

    overlap = pd.DataFrame(
        index=metric_names,
        columns=metric_names,
        dtype=int
    )

    for metric_a in metric_names:

        for metric_b in metric_names:

            overlap.loc[metric_a, metric_b] = len(
                top_sets[metric_a] & top_sets[metric_b]
            )

    overlap.to_csv(
        OUTPUT_ROOT / "top20_overlap.csv"
    )

    print("\nNumber of shared images among top-20 lists:")
    print(overlap)

    return overlap



# EMBEDDING QUALITY DIAGNOSTICS


def calculate_embedding_diagnostics(embeddings):

    """
    Analyze embedding quality for one split.

    No ground-truth labels are accessed.

    Returns:
        Embedding norm statistics
        Per-dimension variance statistics
        Pairwise cosine similarity statistics
    """

    embeddings = np.asarray(
        embeddings,
        dtype=np.float64
    )

    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a 2D array.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite embedding values detected.")

    n_samples, n_dimensions = embeddings.shape

    if n_samples < 2:
        raise ValueError(
            "At least two embeddings are required."
        )

    # --------------------------------------------------------
    # EMBEDDING NORMS
    # --------------------------------------------------------

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    # --------------------------------------------------------
    # PER-DIMENSION VARIANCE
    # --------------------------------------------------------

    dimension_variances = np.var(
        embeddings,
        axis=0
    )

    zero_variance_dimensions = int(
        np.sum(dimension_variances < 1e-12)
    )

    # --------------------------------------------------------
    # PAIRWISE COSINE SIMILARITY
    # --------------------------------------------------------

    normalized = embeddings / (
        norms[:, None] + 1e-12
    )

    similarity_matrix = normalized @ normalized.T

    upper_indices = np.triu_indices(
        n_samples,
        k=1
    )

    pairwise_similarities = similarity_matrix[
        upper_indices
    ]

    return {
        "samples": int(n_samples),
        "dimensions": int(n_dimensions),

        "embedding_norm_mean": float(norms.mean()),
        "embedding_norm_std": float(norms.std()),
        "embedding_norm_min": float(norms.min()),
        "embedding_norm_max": float(norms.max()),

        "dimension_variance_mean": float(
            dimension_variances.mean()
        ),
        "dimension_variance_median": float(
            np.median(dimension_variances)
        ),
        "dimension_variance_min": float(
            dimension_variances.min()
        ),
        "dimension_variance_max": float(
            dimension_variances.max()
        ),

        "zero_variance_dimensions": zero_variance_dimensions,

        "pairwise_cosine_mean": float(
            pairwise_similarities.mean()
        ),
        "pairwise_cosine_std": float(
            pairwise_similarities.std()
        ),
        "pairwise_cosine_min": float(
            pairwise_similarities.min()
        ),
        "pairwise_cosine_max": float(
            pairwise_similarities.max()
        )
    }


def analyze_embeddings():

    print("\nAnalyzing embedding quality...")

    records = []

    for model_name in METRIC_COLUMNS:

        # Only the two actual embedding models are relevant.
        if model_name not in [
            "Custom CNN Cosine",
            "ResNet-18 Cosine"
        ]:
            continue

        folder_name = (
            "custom_cnn"
            if model_name == "Custom CNN Cosine"
            else "resnet18"
        )

        for split in SPLITS:

            feature_path = (
                FEATURE_ROOT
                / folder_name
                / f"{split}_features.npz"
            )

            if not feature_path.exists():
                raise FileNotFoundError(feature_path)

            with np.load(feature_path) as data:

                embeddings = data["embeddings"]

            diagnostics = calculate_embedding_diagnostics(
                embeddings
            )

            diagnostics["model"] = folder_name
            diagnostics["split"] = split

            records.append(diagnostics)

            print(
                f"{folder_name} | {split}: "
                f"{diagnostics['samples']} samples, "
                f"{diagnostics['dimensions']} dimensions, "
                f"mean cosine similarity = "
                f"{diagnostics['pairwise_cosine_mean']:.4f}"
            )

    diagnostics_df = pd.DataFrame(records)

    diagnostics_df.to_csv(
        OUTPUT_ROOT / "embedding_quality.csv",
        index=False
    )

    return diagnostics_df



# SCORE SUMMARY


def calculate_score_summary(df):

    summary = {}

    for metric_name, column in METRIC_COLUMNS.items():

        values = df[column]

        summary[metric_name] = {
            "mean": float(values.mean()),
            "std": float(values.std()),
            "median": float(values.median()),
            "min": float(values.min()),
            "max": float(values.max()),
            "q25": float(values.quantile(0.25)),
            "q75": float(values.quantile(0.75))
        }

    return summary



# SAVE ANALYSIS REPORT


def save_report(
    df,
    correlation,
    overlap,
    embedding_diagnostics
):

    report = {
        "agent_samples": int(len(df)),
        "top_k": TOP_K,

        "diversity_score_summary": calculate_score_summary(df),

        "spearman_correlation": {
            row: {
                col: float(correlation.loc[row, col])
                for col in correlation.columns
            }
            for row in correlation.index
        },

        "top20_overlap": {
            row: {
                col: int(overlap.loc[row, col])
                for col in overlap.columns
            }
            for row in overlap.index
        },

        "embedding_diagnostics": (
            embedding_diagnostics.to_dict(orient="records")
        ),

        "ground_truth_labels_used": False
    }

    output_path = OUTPUT_ROOT / "diversity_analysis_report.json"

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print(f"\nSaved report: {output_path}")



# MAIN


def main():

    print("=" * 70)
    print("SAR RAL DIVERSITY ANALYSIS")
    print("=" * 70)

    create_directories()

    # 1. Load scores
    df = load_diversity_scores()

    # 2. Distribution plots
    plot_score_distributions(df)

    # 3. Correlation analysis
    correlation = calculate_correlations(df)

    # 4. Top candidates
    top_candidates = extract_top_candidates(df)

    # 5. Top candidate overlap
    overlap = calculate_top_k_overlap(top_candidates)

    # 6. Embedding diagnostics
    embedding_diagnostics = analyze_embeddings()

    # 7. Save consolidated report
    save_report(
        df,
        correlation,
        overlap,
        embedding_diagnostics
    )

    # 8. Final summary
    print("\n" + "=" * 70)
    print("DIVERSITY ANALYSIS COMPLETED")
    print("=" * 70)

    print(f"\nOutput directory: {OUTPUT_ROOT}")

    print("\nGenerated files:")
    print("1. plots/diversity_distributions.png")
    print("2. plots/spearman_correlation.png")
    print("3. spearman_correlation.csv")
    print("4. top20_candidates.csv")
    print("5. top20_overlap.csv")
    print("6. embedding_quality.csv")
    print("7. diversity_analysis_report.json")


if __name__ == "__main__":
    main()
