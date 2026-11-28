"""
make_figures.py -- IEEE-style figures + LaTeX/CSV tables from results_*.csv (and optional bp_*.csv)

  python make_figures.py results_cxr.csv results_oct.csv results_fmnist.csv --outdir figs
Every number is computed from the CSVs; nothing is hard-coded.
"""
import sys, os, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "figure.dpi": 150, "savefig.dpi": 600, "axes.grid": True, "grid.alpha": 0.3})
COL, MARK = {}, ["o", "s", "^", "D", "v", "P", "X", "*"]


def ci95(x):
    x = np.asarray(x, float)
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def fewshot_curve(df, task, outdir):
    d = df[df.task == task].copy()
    d["N"] = d.N_per_class.astype(int)
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for i, (v, g) in enumerate(d.groupby("variant", sort=False)):
        s = g.groupby("N").test_auc.agg(["mean", lambda x: ci95(x)])
        s.columns = ["m", "ci"]
        ax.errorbar(s.index, s.m, yerr=s.ci, marker=MARK[i % 8], ms=3, lw=1, capsize=1.5, label=v)
    ax.set_xlabel("Training samples per class"); ax.set_ylabel("Test AUC")
    ax.set_title(f"Few-shot learning: {task.upper()} (mean $\\pm$ 95% CI)", fontsize=8)
    ax.legend(loc="lower right", framealpha=0.9)
    fig.tight_layout(); fig.savefig(f"{outdir}/fig_fewshot_{task}.pdf"); fig.savefig(f"{outdir}/fig_fewshot_{task}.png")
    plt.close(fig)


def ablation_bar(df, task, outdir, N=None):
    d = df[df.task == task].copy()
    if N is not None:
        d = d[d.N_per_class.astype(str) == str(N)]
    s = d.groupby("variant", sort=False).test_auc.agg(["mean", ci95]).reset_index()
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    ax.barh(range(len(s)), s["mean"], xerr=s["ci95"], color="#4C72B0", capsize=2)
    ax.set_yticks(range(len(s))); ax.set_yticklabels(s.variant, fontsize=6)
    lo = max(0, s["mean"].min() - 0.08); ax.set_xlim(lo, min(1.0, s["mean"].max() + 0.05))
    ax.invert_yaxis(); ax.set_xlabel("Test AUC")
    ax.set_title(f"Ablation: {task.upper()}" + (f" (N={N}/class)" if N else ""), fontsize=8)
    fig.tight_layout(); fig.savefig(f"{outdir}/fig_ablation_{task}.pdf"); fig.savefig(f"{outdir}/fig_ablation_{task}.png")
    plt.close(fig)


def generalisation_gap(df, task, outdir):
    d = df[df.task == task]
    s = d.groupby("variant", sort=False)[["train_auc", "test_auc"]].mean()
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    x = np.arange(len(s)); w = 0.38
    ax.bar(x - w / 2, s.train_auc, w, label="Train AUC"); ax.bar(x + w / 2, s.test_auc, w, label="Test AUC")
    ax.set_xticks(x); ax.set_xticklabels(s.index, rotation=35, ha="right", fontsize=5.5)
    ax.set_ylim(max(0, s.min().min() - 0.1), 1.01); ax.legend(); ax.set_ylabel("AUC")
    fig.tight_layout(); fig.savefig(f"{outdir}/fig_gap_{task}.pdf"); fig.savefig(f"{outdir}/fig_gap_{task}.png")
    plt.close(fig)


def timing_plot(df, outdir):
    s = df.groupby(["task", "variant"], sort=False).fit_time_s.mean().reset_index()
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for t, g in s.groupby("task"):
        ax.plot(range(len(g)), g.fit_time_s, marker="o", ms=3, label=t.upper())
    names = s[s.task == s.task.iloc[0]].variant.tolist()
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=5.5)
    ax.set_yscale("log"); ax.set_ylabel("Training time (s)"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{outdir}/fig_timing.pdf"); fig.savefig(f"{outdir}/fig_timing.png")
    plt.close(fig)


def tables(df, outdir):
    """Summary table (mean +- SD) and paired Wilcoxon tests vs base FP."""
    lines = []
    for task, d in df.groupby("task"):
        for N, g in d.groupby("N_per_class"):
            t = g.groupby("variant", sort=False)[["test_auc", "test_acc"]].agg(["mean", "std"]).round(4)
            t.to_csv(f"{outdir}/table_{task}_N{N}.csv")
            base = g[g.variant == "FP (base)"].set_index("rep").test_auc
            for v, gv in g.groupby("variant", sort=False):
                if v == "FP (base)":
                    continue
                x = gv.set_index("rep").test_auc.reindex(base.index)
                try:
                    p = stats.wilcoxon(x, base).pvalue if (x - base).abs().sum() > 0 else 1.0
                except ValueError:
                    p = float("nan")
                lines.append(dict(task=task, N=N, variant=v, mean_diff_vs_base=float((x - base).mean()), wilcoxon_p=p))
    pd.DataFrame(lines).to_csv(f"{outdir}/stats_vs_base.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--outdir", default="figs")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    df = pd.concat([pd.read_csv(c) for c in a.csvs], ignore_index=True)
    for task in df.task.unique():
        d = df[df.task == task]
        if d.N_per_class.astype(str).str.isnumeric().all():
            fewshot_curve(df, task, a.outdir)
            ablation_bar(df, task, a.outdir, N=int(d.N_per_class.astype(int).max()))
        else:
            ablation_bar(df, task, a.outdir)
        generalisation_gap(df, task, a.outdir)
    timing_plot(df, a.outdir)
    tables(df, a.outdir)
    print("Saved to", a.outdir, sorted(os.listdir(a.outdir)))
