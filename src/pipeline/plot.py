"""Paper figures and table bodies from metrics_main.csv, contrasts_main.csv, metrics_grid.csv and attribution_*.csv.

fig1_ceiling_by_signal.png   test AUC against the oracle and observable ceilings across the risk effect and amount noise
fig2_gap_closed.png          share of the base-rate-to-ceiling AUC gap each model closes on the main dataset
fig3_attribution_nulls.png   share of attribution each explanation method gives to amount signal, precision proxies, pure nulls
docs/paper/table_*.tex       table bodies included by paper.tex (never hand-edited)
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
NAME = {"oracle": "Oracle (true z)", "ceiling": "Observable ceiling", "lr_base": "Logistic, contract features",
        "lgb_base": "LightGBM, contract features", "lr_aug": "Logistic, + level and slope",
        "lgb_aug": "LightGBM, + level and slope", "gru": "GRU, raw sequences",
        "gru_ordershuffle": "GRU, order shuffled"}
GROUP_COL = {"amount_signal": "#0072B2", "precision_proxy": "#bdbdbd", "pure_null": "#D55E00"}
GROUP_NAME = {"amount_signal": "Amount signal", "precision_proxy": "Precision proxy",
              "pure_null": "Pure null"}


def fig1(grid: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
    panels = [("beta", grid[(grid.sigma == 1.0) & (grid.prevalence.between(0.035, 0.05))], r"Risk effect size $\beta$ ($\sigma = 1$)"),
              ("sigma", grid[(grid.beta == 1.0) & (grid.prevalence.between(0.035, 0.05))], r"Amount noise $\sigma$ ($\beta = 1$)")]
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
    fig.legend(h, lab, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3)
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
    ax.set_title("Level and slope features close most of the gap")
    ax.set_ylim(y.min() - 0.6, y.max() + 1.2)
    ax.margins(x=0.05)
    return fig


def fig3(attr: pd.DataFrame):
    a = attr.copy()
    a["label"] = a.model.map({"logistic": "Logistic", "lightgbm": "LightGBM", "gru": "GRU",
                              "logistic_permuted_labels": "Permuted labels: logistic",
                              "lightgbm_permuted_labels": "Permuted labels: LightGBM"}) + \
        a.features.map({"base": ", contract", "aug": ", + level and slope", "sequence": ""}) + ", " + \
        a.method.map({"permutation_ap": "permutation", "tree_shap": "TreeSHAP", "abs_coefficient": "|coefficient|",
                      "integrated_gradients": "integrated gradients", "mean_ablation_ap": "channel ablation"})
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
    ax.set_title("Every method gives some credit to pure nulls")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.12 * 14 / len(mean)), ncol=3)
    return fig


PAPER = OUT.parent / "docs" / "paper"
ROW = {"oracle": r"Oracle (true $z$)", "ceiling": "Observable Bayes ceiling",
       "lr_base": "Logistic, contract features", "lgb_base": "LightGBM, contract features",
       "lr_aug": "Logistic, + level and slope", "lgb_aug": "LightGBM, + level and slope",
       "gru": "GRU, raw sequences", "gru_ordershuffle": "GRU, event order shuffled",
       "lr_base_permuted": "Logistic, permuted labels", "lgb_base_permuted": "LightGBM, permuted labels",
       "gru_permuted": "GRU, permuted labels"}
CONTRAST = {"lr_aug - lr_base": "Logistic: + level and slope minus contract features",
            "lgb_aug - lgb_base": "LightGBM: + level and slope minus contract features",
            "gru - lgb_base": "GRU minus LightGBM, contract features",
            "gru - lgb_aug": "GRU minus LightGBM, + level and slope",
            "gru - lr_aug": "GRU minus logistic, + level and slope",
            "ceiling - gru": "Ceiling minus GRU",
            "ceiling - lgb_aug": "Ceiling minus LightGBM, + level and slope",
            "gru - gru_ordershuffle": "GRU minus GRU with order shuffled"}
ATTR = [("a", [("lightgbm", "base", "tree_shap"), ("lightgbm", "aug", "tree_shap"),
               ("logistic", "base", "abs_coefficient"), ("logistic", "aug", "abs_coefficient"),
               ("gru", "sequence", "integrated_gradients")]),
        ("b", [("lightgbm", "base", "permutation_ap"), ("lightgbm", "aug", "permutation_ap"),
               ("logistic", "base", "permutation_ap"), ("logistic", "aug", "permutation_ap"),
               ("gru", "sequence", "mean_ablation_ap")]),
        ("c", [("lightgbm_permuted_labels", "base", "tree_shap"), ("lightgbm_permuted_labels", "aug", "tree_shap"),
               ("logistic_permuted_labels", "base", "abs_coefficient"),
               ("logistic_permuted_labels", "aug", "abs_coefficient")])]
ATTR_NAME = {"lightgbm": "LightGBM", "logistic": "Logistic", "gru": "GRU",
             "base": "contract", "aug": "+ level, slope", "sequence": "sequences",
             "tree_shap": "TreeSHAP", "abs_coefficient": r"$|$coefficient$|$",
             "integrated_gradients": "Integrated gradients", "permutation_ap": "Permutation (AP drop)",
             "mean_ablation_ap": "Channel ablation (AP drop)"}


def signed(x):
    return f"{x:+.3f}"


def tables(main: pd.DataFrame, con: pd.DataFrame, grid: pd.DataFrame, attr: pd.DataFrame):
    """Table bodies for docs/paper/table_*.tex, read only from the result CSVs."""
    m = main.set_index("model")
    out = {}
    rows = []
    for k in ["oracle", "ceiling", None, "lr_base", "lgb_base", "lr_aug", "lgb_aug", "gru", None,
              "gru_ordershuffle", "lr_base_permuted", "lgb_base_permuted", "gru_permuted"]:
        if k is None:
            rows.append(r"\midrule")
            continue
        r = m.loc[k]
        gap = " & " if k == "oracle" else f"{r.gap_auc:.2f} & {r.gap_ap:.2f}"
        rows.append(f"{ROW[k]} & {int(r.seeds)} & {r.auc:.3f} \\scriptsize[{r.auc_lo:.3f}, {r.auc_hi:.3f}] & "
                    f"{r.ap:.3f} \\scriptsize[{r.ap_lo:.3f}, {r.ap_hi:.3f}] & {r.brier:.4f} & {r.log_loss:.4f} & "
                    f"{gap} \\\\")
    out["main"] = rows
    c = con.set_index("contrast")
    out["contrasts"] = [f"{CONTRAST[k]} & {signed(r.auc)} & [{signed(r.auc_lo)}, {signed(r.auc_hi)}] & "
                        f"{signed(r.ap)} & [{signed(r.ap_lo)}, {signed(r.ap_hi)}] \\\\"
                        for k, r in c.loc[list(CONTRAST)].iterrows()]
    g = grid.pivot_table(index=["beta", "sigma", "prevalence"], columns="model", values="auc").sort_index()
    out["grid"] = []
    for (b, s, p), r in g.iterrows():
        cells = [f"{r[k]:.3f}" if k in r and pd.notna(r[k]) else ""
                 for k in ["oracle", "ceiling", "lr_base", "lgb_base", "lr_aug", "lgb_aug", "gru"]]
        out["grid"].append(f"{b:.1f} & {s:.1f} & {100 * p:.1f}\\% & " + " & ".join(cells) + " \\\\")
    per_seed = attr.groupby(["model", "features", "method", "seed", "group"]).share.sum().unstack(fill_value=0)
    for part, keys in ATTR:
        out["attr_" + part] = []
        for mod, fs, meth in keys:
            d = per_seed.loc[(mod, fs, meth)]
            mean, n = 100 * d.mean(), len(d)
            null = f"{mean.pure_null:.0f}" + (f" $\\pm$ {100 * d.pure_null.std():.0f}" if n > 1 else "")
            out["attr_" + part].append(
                f"{ATTR_NAME[mod.replace('_permuted_labels', '')]} & {ATTR_NAME[fs]} & {ATTR_NAME[meth]} & {n} & "
                f"{mean.amount_signal:.0f} & {mean.precision_proxy:.0f} & {null} \\\\")
    return out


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
        main_grid = pd.read_csv(OUT / "metrics_grid.csv")
        for name, rows in tables(main, pd.read_csv(OUT / "contrasts_main.csv"), main_grid, attr).items():
            (PAPER / f"table_{name}.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return figs


if __name__ == "__main__":
    for f in make_all().values():
        plt.close(f)
