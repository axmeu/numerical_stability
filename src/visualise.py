import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def main(distances_dir, out_dir):
    distances_dir = Path(distances_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = pd.read_csv(distances_dir / "all_pairs.csv")
    summary = pd.read_csv(distances_dir / "summary.csv")

    g = sns.FacetGrid(pairs, col="precision", hue="kind",
                      col_wrap=2, sharex=True, sharey=True, height=3.5)
    g.map(sns.kdeplot, "dist", fill=True, common_norm=False, alpha=0.5)
    g.add_legend()
    g.set_titles("{col_name}")
    g.set_axis_labels("Cosine distance", "Density")
    g.savefig(out_dir / "distance_kde_by_precision.png", dpi=200)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 4))
    summary_long = summary.melt(id_vars=["precision"],
                                value_vars=["mean_intra", "mean_inter"],
                                var_name="kind", value_name="mean_dist")
    sns.barplot(data=summary_long, x="precision", y="mean_dist", hue="kind", ax=ax)
    ax.set_ylabel("Mean cosine distance")
    ax.set_title("Intra- vs inter-speaker distances across precisions")
    fig.savefig(out_dir / "mean_distances_bar.png", dpi=200, bbox_inches="tight")
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(summary["precision"], summary["ratio"], marker="o")
    axes[0].set_ylabel("Inter / Intra ratio")
    axes[0].set_title("Discriminability ratio across precisions")
    axes[0].axhline(1, color="grey", linestyle="--", linewidth=0.8)

    axes[1].plot(summary["precision"], summary["time_seconds"], marker="o", color="tab:orange")
    axes[1].set_ylabel("Distance computation time (s)")
    axes[1].set_title("Computation time across precisions")
    fig.savefig(out_dir / "ratio_and_timing.png", dpi=200, bbox_inches="tight")
    plt.close()

    print("Figures saved to", out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--distances-dir", default="outputs/distances")
    parser.add_argument("--output-dir", default="outputs/figures")
    args = parser.parse_args()
    main(args.distances_dir, args.output_dir)