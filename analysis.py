import os
import sys
import logging

from model import Model
import visualizer
import simulation

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import beta as beta_dist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

TREATMENTS = {
    "naive": {"censoring": False},
    "censored": {"censoring": True},
}

PRIORS = {
    "bayes_laplace": {"a": 1, "b": 1},
    "bell_shaped_10": {"a": 10, "b": 10},
    "beta_1_10": {"a": 1, "b": 10},
    "beta_10_1": {"a": 10, "b": 1},
}

if __name__ == "__main__":

    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO)

    logger.info("Creating output directory...")
    
    output_dir = os.path.join(os.path.dirname(__file__), "outputs")
    os.makedirs(output_dir, exist_ok=True)

    logger.info("Fetching input file...")

    file_path = os.path.join(os.path.dirname(__file__), "input.csv")
    m = Model(file_path=file_path)

    int_count = m.interview_count

    logger.info("Gathering dataset parameters...")

    outputs = {}
    for t_name, t_params in TREATMENTS.items():
        for p_name, p_params in PRIORS.items():
            idx = m.run_inference(
                int_count,
                t_params["censoring"],
                a_prior=p_params["a"],
                b_prior=p_params["b"],
            )
            outputs[f"{t_name}_{p_name}"] = {
                "idx": idx,
                "px": m.outputs[idx]["updated_beliefs"],
                "nx": m.outputs[idx]["sample_size"],
                "post": m.outputs[idx]["updated_priors"],
            }

    records = []
    for name, params in outputs.items():
        name = name.split("_")
        treatment = name[0]
        prior = "_".join(name[1:])
        for cs in m.cs:
            for vp in m.vps:
                ci_lower = beta_dist.ppf(
                    0.025, params["post"][cs][vp]["a"], params["post"][cs][vp]["b"]
                )
                ci_upper = beta_dist.ppf(
                    0.975, params["post"][cs][vp]["a"], params["post"][cs][vp]["b"]
                )
                records.append(
                    {
                        "treatment": treatment,
                        "prior": prior,
                        "CS-VP": f"{cs}-{vp}",
                        "p": params["px"][cs][vp],
                        "n": params["nx"][cs][vp],
                        "ci_lower": ci_lower,
                        "ci_upper": ci_upper,
                        "width": ci_upper - ci_lower,
                    }
                )
    df = pd.DataFrame.from_records(records)
    df.to_csv("output.csv")

    cs_vps_n_sorted = (
        df[(df["treatment"] == "naive") & (df["prior"] == "bayes_laplace")]
        .sort_values(["n", "p"], ascending=[False, False])["CS-VP"]
        .to_list()
    )

    """
    Table 1 + 2 - Summary of Overall, Naive, and Censored Findings
    """

    logger.info("Generating Tables 1 and 2...")

    interview_count = (
        m.df.groupby("CS")["Interview"].nunique().rename("Interview Count")
    )
    interviews_with_need = (
        m.df[m.df["CS_score"] == 1]
        .groupby("CS")["Interview"]
        .nunique()
        .rename("Interviews with Need")
    )
    cs_need_rate = (interviews_with_need / interview_count).rename("CS Need Rate")

    observations_imp = (
        m.df[(m.df["CS_score"] == 1) & (m.df["VP_score"].isna())]
        .groupby("CS")["VP_score"]
        .size()
        .rename("Implicit Observations")
    )
    observations_exp = (
        m.df[(m.df["CS_score"] == 1) & (m.df["VP_score"].notna())]
        .groupby("CS")["VP_score"]
        .size()
        .rename("Explicit Observations")
    )
    observation_count = (observations_imp + observations_exp).rename(
        "Observation Count"
    )
    obs_exp_rate = (observations_exp / observation_count).rename(
        "Explicit Observation Rate"
    )

    vp_df = df.copy()
    vp_df[["CS", "VP"]] = df["CS-VP"].str.split("-", expand=True)
    naive_cov = vp_df[
        (vp_df["treatment"] == "naive") & (vp_df["prior"] == "bayes_laplace")
    ].pivot(index="CS", columns="VP", values="n")
    naive_cov_rate = (
        naive_cov[(naive_cov > 0)].count(axis="columns") / len(naive_cov.columns)
    ).rename("VP Coverage (Naive)")
    censored_cov = vp_df[
        (vp_df["treatment"] == "censored") & (vp_df["prior"] == "bayes_laplace")
    ].pivot(index="CS", columns="VP", values="n")
    censored_cov_rate = (
        censored_cov[(censored_cov > 0)].count(axis="columns")
        / len(censored_cov.columns)
    ).rename("VP Coverage (Censored)")
    core_summary = pd.concat(
        [
            interview_count,
            cs_need_rate,
            observation_count,
            obs_exp_rate,
            naive_cov_rate,
            censored_cov_rate,
        ],
        axis="columns",
    )
    core_summary.to_csv(os.path.join(output_dir, "table1_core.csv"))

    vp_summary_data = {}
    for name, group in vp_df.groupby(["treatment", "prior"]):
        vp_summary_data[name] = {
            "vp": group.pivot(index="CS", columns="VP", values="p").idxmax(
                axis="columns"
            ),
            "p": group.pivot(index="CS", columns="VP", values="p").max(axis="columns"),
        }
    vp_summary = pd.DataFrame(
        {
            (treatment, prior): data["vp"]
            for (treatment, prior), data in vp_summary_data.items()
        }
    )
    vp_summary.to_csv(os.path.join(output_dir, "table1_vp.csv"))

    p_summary = pd.DataFrame(
        {
            (treatment, prior): data["p"]
            for (treatment, prior), data in vp_summary_data.items()
        }
    )
    p_summary.to_csv(os.path.join(output_dir, "table1_p.csv"))

    """
    Figure 1 - Heatmaps of Naive, Censored, Differential, and Change in Sample Size
    """

    logger.info("Generating Figure 1...")

    fig, axs = plt.subplots(
        2, 2, sharex="row", sharey="col", figsize=(12, 10), layout="constrained"
    )
    ax_dict = {
        "naive_bayes_laplace": axs[0, 0],
        "censored_bayes_laplace": axs[0, 1],
        "delta_p": axs[1, 0],
        "delta_n": axs[1, 1],
    }

    df_hm = df.copy()
    df_hm[["CS", "VP"]] = df_hm["CS-VP"].str.split("-", expand=True)
    df_hm = df_hm.sort_values(["CS", "VP"], ascending=[True, True])

    naive_bayes_laplace = df_hm[
        (df_hm["treatment"] == "naive") & (df_hm["prior"] == "bayes_laplace")
    ]

    # Panel 1: Mean Posterior Likelihood of Naive Bayes-Laplace Treatment
    visualizer.generate_heatmap(
        ax=ax_dict["naive_bayes_laplace"],
        hm_color=naive_bayes_laplace.pivot(index="CS", columns="VP", values="p"),
        hm_annot=naive_bayes_laplace.pivot(index="CS", columns="VP", values="n"),
        cmap="Reds",
        vmin=0,
    )
    ax_dict["naive_bayes_laplace"].set_title("Mean Posterior Likelihood (Naive)")

    censored_bayes_laplace = df_hm[
        (df_hm["treatment"] == "censored") & (df_hm["prior"] == "bayes_laplace")
    ]

    # Panel 2: Mean Posterior Likelihood of Censored Bayes-Laplace Treatment
    visualizer.generate_heatmap(
        ax=ax_dict["censored_bayes_laplace"],
        hm_color=censored_bayes_laplace.pivot(index="CS", columns="VP", values="p"),
        hm_annot=censored_bayes_laplace.pivot(index="CS", columns="VP", values="n"),
        cmap="Reds",
        vmin=0,
    )
    ax_dict["censored_bayes_laplace"].set_title("Mean Posterior Likelihood (Censored)")

    # Panel 3: Differential Posterior Likelihood between Censored and Naive Bayes-Laplace Treatments
    delta_pn = (
        (
            censored_bayes_laplace.set_index(["CS", "VP"])[["p", "n"]]
            - naive_bayes_laplace.set_index(["CS", "VP"])[["p", "n"]]
        )
        .reset_index()
        .rename(columns={"p": "p_diff", "n": "n_diff"})
    )

    merged = censored_bayes_laplace[["CS", "VP", "p", "n"]].merge(
        naive_bayes_laplace[["CS", "VP", "p", "n"]],
        on=["CS", "VP"],
        how="inner",
        suffixes=("_censored", "_naive"),
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        merged["n_pct"] = (merged["n_censored"] - merged["n_naive"]) / merged["n_naive"]
    merged.loc[(merged["n_naive"] == 0), "n_pct"] = 0.0

    delta_pn = delta_pn.merge(
        merged[["CS", "VP", "n_pct"]],
        on=["CS", "VP"],
        how="left",
    )

    visualizer.generate_heatmap(
        ax=ax_dict["delta_p"],
        hm_color=delta_pn.pivot(index="CS", columns="VP", values="p_diff"),
        hm_annot=True,
        annot_fmt=".2f",
        cmap="Reds",
        vmin=0,
    )
    ax_dict["delta_p"].set_title("Difference in Mean Posterior Likelihood")

    # Panel 4: Differential Sample Size and Pct Change Between Censored and Naive Bayes-Laplace Treatments
    visualizer.generate_heatmap(
        ax=ax_dict["delta_n"],
        hm_color=delta_pn.pivot(index="CS", columns="VP", values="n_pct"),
        hm_annot=delta_pn.pivot(index="CS", columns="VP", values="n_diff"),
        cmap="Blues_r",
        vmin=delta_pn["n_pct"].min(),
        vmax=0,
    )
    ax_dict["delta_n"].set_title("Percent Change in Sample Size")

    for name, ax in ax_dict.items():
        ax.set_xlabel("")
        ax.set_ylabel("")
        if name in ("naive_bayes_laplace", "censored_bayes_laplace"):
            ax.set_xticklabels([])
            ax.tick_params(bottom=False)
        if name in ("censored_bayes_laplace", "delta_n"):
            ax.set_yticklabels([])
            ax.tick_params(left=False)

    fig.savefig(os.path.join(output_dir, "fig1.svg"))

    """
    Figure 2 - Series of plots showing how censoring impacts CS-VP scores
    By removing noise, true signal prevails and gives more reliable estimates. 
    Secondarily, shows robustness to priors (Panel C)
    """

    logger.info("Generating Figure 2...")

    fig, axs = plt.subplots(3, 1, sharex="row", figsize=(12, 12), layout="constrained")
    ax_dict = {
        "signal_noise": axs[0],
        "bayes_laplace_p": axs[1],
        "mean_p": axs[2],
    }

    bar_series = {"signal": [], "noise": []}
    scatter_series = {
        prior: {"naive": [], "censored": []} for prior in df["prior"].unique()
    }
    for i, cs_vp in enumerate(cs_vps_n_sorted):
        cs, vp = cs_vp.split("-")
        snr_df = m.df[(m.df["CS"] == cs) & (m.df["VP"] == vp) & (m.df["CS_score"] == 1)]
        bar_series["signal"].append(len(snr_df[snr_df["VP_score"].notna()]))
        bar_series["noise"].append(len(snr_df[snr_df["VP_score"].isna()]))
        for prior in df["prior"].unique():
            naive_df = df[(df["treatment"] == "naive") & (df["prior"] == prior)]
            censored_df = df[(df["treatment"] == "censored") & (df["prior"] == prior)]
            scatter_series[prior]["naive"].append(
                naive_df[naive_df["CS-VP"] == cs_vp]["p"].values
            )
            scatter_series[prior]["censored"].append(
                censored_df[censored_df["CS-VP"] == cs_vp]["p"].values
            )

    visualizer.generate_bar_chart(
        ax=ax_dict["signal_noise"],
        x=cs_vps_n_sorted,
        ys=bar_series,
    )
    ax_dict["signal_noise"].set_title("Signal and Noise per CS-VP")

    visualizer.generate_dot_plot(
        ax=ax_dict["bayes_laplace_p"],
        x=cs_vps_n_sorted,
        ys=scatter_series["bayes_laplace"],
    )
    ax_dict["bayes_laplace_p"].set_title(
        "Mean Posterior Likelihood per CS-VP (Bayes-Laplace)"
    )

    scatter_p = {"naive": [], "censored": []}
    scatter_sd = {"naive": [], "censored": []}
    for idx, _ in enumerate(cs_vps_n_sorted):
        naive = [scatter_series[k]["naive"][idx] for k, _ in scatter_series.items()]
        censored = [
            scatter_series[k]["censored"][idx] for k, _ in scatter_series.items()
        ]
        scatter_p["naive"].append(np.mean(naive))
        scatter_p["censored"].append(np.mean(censored))
        scatter_sd["naive"].append(np.std(naive))
        scatter_sd["censored"].append(np.std(censored))

    visualizer.generate_dot_plot(
        ax=ax_dict["mean_p"],
        x=cs_vps_n_sorted,
        ys=scatter_p,
        var_shading=scatter_sd,
    )
    ax_dict["mean_p"].set_title("Mean Posterior Likelihood per CS-VP (All Priors)")

    cs_list = [cs_vp.split("-")[0] for cs_vp in cs_vps_n_sorted]
    cs_labels = sorted(set(cs_list), key=cs_list.index)
    for name, ax in ax_dict.items():
        ax.grid(which="major", axis="both", color="black", alpha=0.25)
        if name in ("signal_noise", "bayes_laplace_p"):
            ax.set_xlabel("")
        if name == "mean_p":
            ax2 = ax.secondary_xaxis(location=0)
            ax2.set_xlabel(
                "Customer Segment - Value Proposition Pairs (sorted by Sample Size)"
            )
            ax2.set_xticks(
                [i + 4 for i in range(0, len(m.cs) * len(m.vps), 9)],
                labels=cs_labels,
            )
            ax2.tick_params("x", length=0)
        if name in ("bayes_laplace_p", "mean_p"):
            ax.set_xticks(
                [i - 0.5 for i in range(0, len(m.cs) * len(m.vps), 9)], labels=[]
            )
        if name == "signal_noise":
            ax.set_xticks([i for i in range(0, len(m.cs) * len(m.vps), 9)], labels=[])

    fig.savefig(os.path.join(output_dir, "fig2.svg"))

    """
    Table 3 - Impact of censoring on rank correlation between priors
    """

    logger.info("Generating Table 2...")

    pivot = df.pivot_table(index="CS-VP", columns=["treatment", "prior"], values="p")
    corr = pivot.corr(method="spearman")
    corr.to_csv(os.path.join(output_dir, "table2.csv"))

    """
    Figure S1 - Credible Intervals for CS-VP pairs in both treatments (Bayes-LaPlace Prior)
    """

    logger.info("Generating Figure S1...")

    fig, axs = plt.subplots(
        2, 2, sharex="row", sharey="col", figsize=(12, 10), layout="constrained"
    )
    ax_dict = {
        "naive_lower": axs[0, 0],
        "naive_upper": axs[0, 1],
        "censored_lower": axs[1, 0],
        "censored_upper": axs[1, 1],
    }

    # Panel 1: Credible Interval Lower Bound of Naive Bayes-Laplace Treatment
    visualizer.generate_heatmap(
        ax=ax_dict["naive_lower"],
        hm_color=naive_bayes_laplace.pivot(index="CS", columns="VP", values="ci_lower"),
        hm_annot=True,
        annot_fmt=".2f",
        cmap="Reds",
        vmin=0,
    )
    ax_dict["naive_lower"].set_title("Credible Interval Lower Bound (Naive)")

    # Panel 2: Credible Interval Upper Bound of Naive Bayes-Laplace Treatment
    visualizer.generate_heatmap(
        ax=ax_dict["naive_upper"],
        hm_color=naive_bayes_laplace.pivot(index="CS", columns="VP", values="ci_upper"),
        hm_annot=True,
        annot_fmt=".2f",
        cmap="Reds",
        vmin=0,
    )
    ax_dict["naive_upper"].set_title("Credible Interval Upper Bound (Naive)")

    # Panel 3: Credible Interval Lower Bound of Censored Bayes-Laplace Treatment
    visualizer.generate_heatmap(
        ax=ax_dict["censored_lower"],
        hm_color=censored_bayes_laplace.pivot(
            index="CS", columns="VP", values="ci_lower"
        ),
        hm_annot=True,
        annot_fmt=".2f",
        cmap="Reds",
        vmin=0,
    )
    ax_dict["censored_lower"].set_title("Credible Interval Lower Bound (Censored)")

    # Panel 4: Credible Interval Upper Bound of Censored Bayes-Laplace Treatment
    visualizer.generate_heatmap(
        ax=ax_dict["censored_upper"],
        hm_color=censored_bayes_laplace.pivot(
            index="CS", columns="VP", values="ci_upper"
        ),
        hm_annot=True,
        annot_fmt=".2f",
        cmap="Reds",
        vmin=0,
    )
    ax_dict["censored_upper"].set_title("Credible Interval Upper Bound (Censored)")

    for name, ax in ax_dict.items():
        ax.set_xlabel("")
        ax.set_ylabel("")
        if name in ("naive_lower", "naive_upper"):
            ax.set_xticklabels([])
            ax.tick_params(bottom=False)
        if name in ("naive_upper", "censored_upper"):
            ax.set_yticklabels([])
            ax.tick_params(left=False)

    fig.savefig(os.path.join(output_dir, "figs1.svg"))

    """
    Figure S2 - Results of Simulated Explicit Rejection Rates
    """

    logger.info("Checking for pre-loaded sweep file...")
    
    param_sweep = np.linspace(0, 1.0, 101)

    sweep_path = os.path.join(output_dir, "rejection_sweep.csv")
    if os.path.exists(sweep_path):
        sweep_df = pd.read_csv(sweep_path)
    else:
        sweep_df = simulation.run_rejection_sweep(
            m.df, param_sweep, a_prior=1, b_prior=1, n_seeds=50, random_seed=15
        )
        sweep_df.to_csv(sweep_path, index=False)

    logger.info("Generating Figure S2...")

    # based on sample size terciles for censored treatment distribution
    bins = [0, 2, 7, np.inf]
    bin_labels = ["low (n ≤ 2)", "mid (2 < n ≤ 7)", "high (n > 7)"]
    bin_colors = ["red", "orange", "green"]
    sweep_df["n_bin"] = pd.cut(sweep_df["n"], bins=bins, labels=bin_labels)

    agg = (
        sweep_df.groupby(["rejection_rate", "n_bin"])
        .agg(
            p_mean=("p", "mean"),
            p_std=("p", "std"),
            width_mean=("width", "mean"),
            width_std=("width", "std"),
        )
        .reset_index()
    )

    naive_p = naive_bayes_laplace["p"].mean()
    naive_p_std = naive_bayes_laplace["p"].std()
    naive_width = naive_bayes_laplace["width"].mean()
    naive_width_std = naive_bayes_laplace["width"].std()
    
    fig, axs = plt.subplots(
        2, 1, figsize=(6, 12), layout="constrained", sharex=True,
    )
    ax_dict = {
        "mpl": axs[0],
        "ci_width": axs[1],
    }

    for idx, label in enumerate(bin_labels):
        bin_df = agg[agg["n_bin"] == label]
        for ax_key, y_col, std_col in [
            ("mpl", "p_mean", "p_std"),
            ("ci_width", "width_mean", "width_std"),
        ]:
            ax_dict[ax_key].plot(
                bin_df["rejection_rate"], bin_df[y_col],
                color=bin_colors[idx], linewidth=1.5, label=f"censored {label}",
            )
            ax_dict[ax_key].fill_between(
                bin_df["rejection_rate"],
                bin_df[y_col] - bin_df[std_col],
                bin_df[y_col] + bin_df[std_col],
                color=bin_colors[idx], alpha=0.15,
            )

    for ax_key, naive_ref, naive_std in [
        ("mpl", naive_p, naive_p_std),
        ("ci_width", naive_width, naive_width_std),
    ]:
        ax_dict[ax_key].axhline(naive_ref, color="black", linestyle="--", linewidth=1.5, label="naive (overall)")
        ax_dict[ax_key].fill_between(
            param_sweep,
            naive_ref - naive_std,
            naive_ref + naive_std,
            color="black", alpha=0.10,
        )
        ax_dict[ax_key].set_ylim(0, 1)
        ax_dict[ax_key].margins(0)
        ax_dict[ax_key].legend()
        ax_dict[ax_key].grid("both")
        
    ax_dict["mpl"].set_ylabel("Mean Posterior Likelihood")
    ax_dict["ci_width"].set_ylabel("95% Credible Interval Width")
    ax_dict["ci_width"].set_xlabel("Explicit Rejection Rate")

    fig.savefig(os.path.join(output_dir, "figs2.svg"))

    logger.info("Analysis complete. Please check output folder.")

