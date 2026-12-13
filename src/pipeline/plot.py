"""Paper figures from metrics_main.csv, metrics_grid.csv and attribution_*.csv (plain matplotlib).

fig1_ceiling_by_signal.png   test AUC against the oracle and observable ceilings across risk_beta and amount noise
fig2_gap_closed.png          share of the base-rate-to-ceiling AUC gap each model closes on the main dataset
fig3_attribution_nulls.png   share of attribution each explanation method gives to amount signal, precision proxies, pure nulls
Returns the figure objects from make_all() so a caller can run layout checks.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import os  # noqa: E402
OUT = Path(os.environ.get("SEQCREDIT_OUT", Path(__file__).resolve().parents[2] / "results")).resolve()

STYLE = {"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
         "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
         "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42}

# One colour per entity, reused in every figure (Okabe-Ito based, colour-vision safe).
COL = {"oracle": "#000000", "ceiling": "#7f7f7f", "lr_base": "#9ecae1", "lgb_base": "#fdd0a2",
       "lr_aug": "#0072B2", "lgb_aug": "#E69F00", "gru": "#009E73", "gru_ordershuffle": "#8fd1b8"}
NAME = {"oracle": "Oracle (knows z)", "ceiling": "Observable ceiling", "lr_base": "Logistic, shipped",
        "lgb_base": "LightGBM, shipped", "lr_aug": "Logistic + trend",
        "lgb_aug": "LightGBM + trend", "gru": "GRU, sequences",
        "gru_ordershuffle": "GRU, order shuffled"}
GROUP_COL = {"amount_signal": "#0072B2", "precision_proxy": "#bdbdbd", "pure_null": "#D55E00"}
GROUP_NAME = {"amount_signal": "Amount signal", "precision_proxy": "Precision proxy",
              "pure_null": "Known null"}


def fig1(grid: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
    panels = [("beta", grid[(grid.sigma == 1.0) & (grid.prevalence.between(0.035, 0.05))], "Risk effect size (risk_beta)"),
              ("sigma", grid[(grid.beta == 1.0) & (grid.prevalence.between(0.035, 0.05))], "Transaction amount noise (log sigma)")]
    order = ["oracle", "ceiling", "lgb_aug", "lr_aug", "gru", "lgb_base", "lr_base"]
    for ax, (var, df, xlabel) in zip(axes, panels):
        for k in order:
            s = df[df.model == k].sort_values(var)
            if s.empty:
                continue
            style = dict(color=COL[k], lw=1.6 if k in ("oracle", "ceiling") else 1.2, ms=4,
                         ls="--" if k in ("oracle", "ceiling") else "-", marker="o", label=NAME[k])
            ax.errorbar(s[var], s.auc, yerr=[s.auc - s.auc_lo, s.auc_hi - s.auc], capsize=2, elinewidth=0.7, **style)
        ax.set_xlabel(xlabel)
        ax.set_xticks(sorted(df[var].unique()))
        ax.margins(x=0.08)
    axes[0].set_ylabel("Test ROC-AUC")
    axes[0].set_title("Stronger risk signal lifts every model")
    axes[1].set_title("Amount noise moves the ceiling little")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=4)
    return fig


def fig2(main: pd.DataFrame):
    keys = ["lr_base", "lgb_base", "lr_aug", "lgb_aug", "gru", "gru_ordershuffle"]
    df = main.set_index("model").reindex([k for k in keys if k in set(main.model)])
    fig, ax = plt.subplots(figsize=(3.02, 2.6))
    y = np.arange(len(df))[::-1]
    for yi, (k, r) in zip(y, df.iterrows()):
        ax.errorbar(r.gap_auc, yi, xerr=[[r.gap_auc - r.gap_auc_lo], [r.gap_auc_hi - r.gap_auc]],
                    fmt="o", color=COL[k], ms=5, capsize=2, elinewidth=0.8)
    ax.axvline(1.0, color=COL["ceiling"], ls="--", lw=1)
    ax.text(1.0, y.max() + 0.6, "ceiling", ha="center", va="bottom", fontsize=7, color=COL["ceiling"])
    ax.set_yticks(y)
    ax.set_yticklabels([NAME[k] for k in df.index])
    ax.set_xlabel("Share of AUC gap closed")
    ax.set_title("A trend feature closes most of the gap")
    ax.set_ylim(y.min() - 0.6, y.max() + 1.2)
    ax.margins(x=0.05)
    return fig


def fig3(attr: pd.DataFrame):
    a = attr.copy()
    a["label"] = a.model.map({"logistic": "Logistic", "lightgbm": "LightGBM", "gru": "GRU",
                              "logistic_permuted_labels": "Permuted labels: logistic",
                              "lightgbm_permuted_labels": "Permuted labels: LightGBM"}) + \
        a.features.map({"base": ", shipped", "aug": " + trend", "sequence": ""}) + ", " + \
        a.method.map({"permutation_ap": "permutation", "tree_shap": "TreeSHAP", "abs_coefficient": "|coef|",
                      "integrated_gradients": "int. gradients", "mean_ablation_ap": "ablation"})
    per_seed = a.groupby(["label", "seed", "group"]).share.sum().unstack(fill_value=0)
    mean = per_seed.groupby(level=0).mean()
    sd = per_seed.groupby(level=0).std().fillna(0)
    mean = mean.sort_values("pure_null")
    fig, ax = plt.subplots(figsize=(6.2, 0.3 * len(mean) + 1.0))
    left = np.zeros(len(mean))
    yy = np.arange(len(mean))
    for g in ["amount_signal", "precision_proxy", "pure_null"]:
        ax.barh(yy, mean[g], left=left, color=GROUP_COL[g], label=GROUP_NAME[g], height=0.65)
        left += mean[g].values
    for yi, (lab, r) in enumerate(mean.iterrows()):
        sdv = sd.loc[lab, "pure_null"]
        ax.text(1.02, yi, f"{r.pure_null:.0%}" + (f" ± {sdv:.0%}" if sdv > 0 else ""), va="center",
                fontsize=8, color=GROUP_COL["pure_null"])
    ax.set_yticks(yy)
    ax.set_yticklabels(mean.index)
    ax.set_xlim(0, 1.2)
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.set_xlabel("Share of total attribution")
    ax.set_title("Every method credits features the generator makes irrelevant")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.12 * 14 / len(mean)), ncol=3)
    return fig


def make_all(save=True):
    plt.rcParams.update(STYLE)
    main = pd.read_csv(OUT / "metrics_main.csv")
    grid = pd.read_csv(OUT / "metrics_grid.csv")
    # The beta 1.0 / sigma 1.0 GRU point is the main study's 5-seed mean (grid GRU runs are seed 0 only).
    main_cell = grid[(grid.beta == 1.0) & (grid.sigma == 1.0) & grid.prevalence.between(0.035, 0.05)]
    gru_main = main[main.model == "gru"].assign(beta=1.0, sigma=1.0, prevalence=main_cell.prevalence.iloc[0],
                                                setting=main_cell.setting.iloc[0])
    grid = pd.concat([grid, gru_main[grid.columns.intersection(gru_main.columns)]], ignore_index=True)
    attr = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("attribution_*.csv"))], ignore_index=True)
    figs = {"fig1_ceiling_by_signal.png": fig1(grid), "fig2_gap_closed.png": fig2(main),
            "fig3_attribution_nulls.png": fig3(attr)}
    if save:
        for name, f in figs.items():
            (OUT / "figures").mkdir(parents=True, exist_ok=True)
            f.savefig(OUT / "figures" / name)
    return figs


if __name__ == "__main__":
    for f in make_all().values():
        plt.close(f)
