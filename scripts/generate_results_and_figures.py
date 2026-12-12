#!/usr/bin/env python3
"""
Phase 5 Post-processing: Aggregate all baseline & SYNC-Explorer trial JSONs,
generate results/summary_tables.md & results/summary_tables.csv,
and render 4 publication-grade 300 DPI figures (.png + .pdf) in results/figures/.
"""

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})


def m_std(vals):
    if not vals:
        return 0.0, 0.0
    if len(vals) == 1:
        return vals[0], 0.0
    return statistics.mean(vals), statistics.stdev(vals)


def fmt_ms(vals, dec=1):
    mu, sd = m_std(vals)
    return f"{mu:.{dec}f} ± {sd:.{dec}f}"


def pct_improve(base_vals, new_vals, lower_is_better=True):
    b_mu, _ = m_std(base_vals)
    n_mu, _ = m_std(new_vals)
    if b_mu == 0:
        return 0.0
    if lower_is_better:
        return 100.0 * (b_mu - n_mu) / b_mu
    return 100.0 * (n_mu - b_mu) / b_mu


def load_all_trials(ws: Path):
    base_files = sorted((ws / "results" / "baseline_repro" / "trials").glob("*.json"))
    sync_files = sorted((ws / "results" / "sync_explorer" / "trials").glob("*.json"))

    baseline = []
    for f in base_files:
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("exploration_time_s", 0.0) >= 2.0 and d.get("final_coverage_pct", 0.0) >= 30.0:
            d["_tag"] = f.stem
            baseline.append(d)

    sync = []
    for f in sync_files:
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("exploration_time_s", 0.0) >= 2.0 and d.get("final_coverage_pct", 0.0) >= 30.0:
            d["_tag"] = f.stem
            sync.append(d)

    return baseline, sync


def rc_label(rc):
    return "inf" if rc >= 9000.0 else f"{int(round(rc))}m"


def stats_row(group_name, method, scene, dn, rc_lbl, recs):
    ts = [r["exploration_time_s"] for r in recs]
    ls = [r["total_path_length_m"] for r in recs]
    vs = [r["avg_velocity_mps"] for r in recs]
    rs = [r["redundant_exploration_ratio_pct"] for r in recs]
    as_ = [r["mean_aoi_s"] for r in recs]
    cs = [r.get("final_coverage_pct", 100.0) for r in recs]
    t_m, t_s = m_std(ts)
    l_m, l_s = m_std(ls)
    v_m, v_s = m_std(vs)
    r_m, r_s = m_std(rs)
    a_m, a_s = m_std(as_)
    c_m, c_s = m_std(cs)
    return {
        "exp_group": group_name,
        "method": method,
        "scene": scene,
        "drone_num": dn,
        "r_comm": rc_lbl,
        "n": len(recs),
        "t_mean": t_m, "t_std": t_s,
        "l_mean": l_m, "l_std": l_s,
        "v_mean": v_m, "v_std": v_s,
        "r_mean": r_m, "r_std": r_s,
        "a_mean": a_m, "a_std": a_s,
        "c_mean": c_m, "c_std": c_s,
        "_raw": recs,
    }


def interpolate_cov(recs, t_grid):
    curves = []
    for r in recs:
        pts = r.get("coverage_timeseries", [])
        if not pts:
            continue
        xs = np.array([p[0] for p in pts], dtype=float)
        ys = np.array([p[1] for p in pts], dtype=float)
        # Ensure monotonic x and extend final coverage up to T_max
        order = np.argsort(xs)
        xs, ys = xs[order], ys[order]
        interp_y = np.interp(t_grid, xs, ys, left=ys[0], right=ys[-1])
        curves.append(interp_y)
    if not curves:
        return np.zeros_like(t_grid), np.zeros_like(t_grid)
    arr = np.vstack(curves)
    return np.mean(arr, axis=0), np.std(arr, axis=0)


def plot_fig1_coverage(fig_dir: Path, baseline, sync):
    scenes = [
        ("cubicle_office", "Cubicle Office (30×30×5 m³)"),
        ("open_plan_office", "Open-plan Office (35×30×5 m³)"),
        ("octa_maze", "Octa Maze (35×35×5 m³)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), sharey=True)
    t_grid = np.linspace(0, 220, 221)

    for ax, (sc, title) in zip(axes, scenes):
        c2_5 = [r for r in baseline if r["map_model"] == sc and r["drone_num"] == 4 and rc_label(r["r_comm"]) == "5m"]
        c2_inf = [r for r in baseline if r["map_model"] == sc and r["drone_num"] == 4 and rc_label(r["r_comm"]) == "inf"]
        sy_5 = [r for r in sync if r["experiment_group"] == "exp1_main" and r["map_model"] == sc and r["drone_num"] == 4]

        for recs, lbl, col, ls in [
            (c2_5, "C²-Explorer (No-Sync, 5 m)", "#1f77b4", "--"),
            (sy_5, "SYNC-Explorer (Ours, 5 m)", "#d62728", "-"),
            (c2_inf, "C²-Explorer (Ideal ∞)", "#2ca02c", ":"),
        ]:
            mu, sd = interpolate_cov(recs, t_grid)
            ax.plot(t_grid, mu, color=col, linestyle=ls, linewidth=2.0, label=lbl)
            ax.fill_between(t_grid, np.clip(mu - sd, 0, 100), np.clip(mu + sd, 0, 100), color=col, alpha=0.14)

        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.set_xlim(0, 220)
        ax.set_ylim(0, 103)
    axes[0].set_ylabel("Exploration Coverage (%)")
    axes[0].legend(loc="lower right", frameon=True)
    fig.suptitle("4-UAV Coverage Evolution Across Three Indoor Scenarios (Mean ± 1σ)", fontsize=12, y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig1_coverage_curves.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_ablation(fig_dir: Path, ab_rows):
    variants = ["SYNC-Explorer (Full)", "No-Sync (C²-Explorer)", "Hard-Rendezvous", "No-Contiguity"]
    short_lbls = ["SYNC-Full\n(Ours)", "No-Sync\n(Baseline)", "Hard-\nRendezvous", "No-\nContiguity"]
    colors = ["#d62728", "#1f77b4", "#ff7f0e", "#9467bd"]

    t_means = [ab_rows[v]["t_mean"] for v in variants]
    t_stds = [ab_rows[v]["t_std"] for v in variants]
    l_means = [ab_rows[v]["l_mean"] for v in variants]
    l_stds = [ab_rows[v]["l_std"] for v in variants]
    r_means = [ab_rows[v]["r_mean"] for v in variants]
    r_stds = [ab_rows[v]["r_std"] for v in variants]
    a_means = [ab_rows[v]["a_mean"] for v in variants]
    a_stds = [ab_rows[v]["a_std"] for v in variants]

    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.8))
    x = np.arange(len(variants))
    panels = [
        (axes[0], t_means, t_stds, "Exploration Time (s)", "(a) Time"),
        (axes[1], l_means, l_stds, "Total Path Length (m)", "(b) Path Length"),
        (axes[2], r_means, r_stds, "Redundant Ratio (%)", "(c) Redundancy"),
        (axes[3], a_means, a_stds, "Mean AoI (s)", "(d) Mean AoI"),
    ]
    for ax, ms, sds, ylabel, title in panels:
        bars = ax.bar(x, ms, yerr=sds, capsize=4, color=colors, alpha=0.88, edgecolor="black", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(short_lbls, fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        for b, m in zip(bars, ms):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.02, f"{m:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylim(0, max(m + s for m, s in zip(ms, sds)) * 1.18)

    fig.suptitle("Ablation Study on Open-plan Office (4 UAVs, r_comm = 5 m, 10 seeds)", fontsize=12, y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig2_ablation_bar.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_comm_range(fig_dir: Path, comm_rows):
    radii_lbls = ["3m", "5m", "10m", "15m", "inf"]
    x_ticks = ["3 m", "5 m", "10 m", "15 m", "∞"]
    x = np.arange(len(radii_lbls))

    c2_t = [comm_rows[("C2-Explorer", r)]["t_mean"] for r in radii_lbls]
    c2_ts = [comm_rows[("C2-Explorer", r)]["t_std"] for r in radii_lbls]
    sy_t = [comm_rows[("SYNC-Explorer", r)]["t_mean"] for r in radii_lbls]
    sy_ts = [comm_rows[("SYNC-Explorer", r)]["t_std"] for r in radii_lbls]

    c2_l = [comm_rows[("C2-Explorer", r)]["l_mean"] for r in radii_lbls]
    c2_ls = [comm_rows[("C2-Explorer", r)]["l_std"] for r in radii_lbls]
    sy_l = [comm_rows[("SYNC-Explorer", r)]["l_mean"] for r in radii_lbls]
    sy_ls = [comm_rows[("SYNC-Explorer", r)]["l_std"] for r in radii_lbls]

    c2_a = [comm_rows[("C2-Explorer", r)]["a_mean"] for r in radii_lbls]
    sy_a = [comm_rows[("SYNC-Explorer", r)]["a_mean"] for r in radii_lbls]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    # Left: Dual-axis Time & Path
    ln1 = ax1.errorbar(x - 0.05, c2_t, yerr=c2_ts, fmt="o--", color="#1f77b4", capsize=3, lw=1.8, label="C²-Explorer Time (s)")
    ln2 = ax1.errorbar(x + 0.05, sy_t, yerr=sy_ts, fmt="s-", color="#d62728", capsize=3, lw=2.0, label="SYNC-Explorer Time (s)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(x_ticks)
    ax1.set_xlabel("Communication Radius r_comm")
    ax1.set_ylabel("Exploration Time (s)", color="#222222")
    ax1.set_title("(a) Exploration Time & Path Length vs. r_comm")

    ax1b = ax1.twinx()
    ln3 = ax1b.errorbar(x - 0.05, c2_l, yerr=c2_ls, fmt="^:", color="#17becf", capsize=3, lw=1.6, label="C²-Explorer Path (m)")
    ln4 = ax1b.errorbar(x + 0.05, sy_l, yerr=sy_ls, fmt="D-.", color="#ff7f0e", capsize=3, lw=1.8, label="SYNC-Explorer Path (m)")
    ax1b.set_ylabel("Total Path Length (m)", color="#555555")
    ax1b.grid(False)

    lines = [ln1, ln2, ln3, ln4]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper right", fontsize=8)

    # Right: Mean AoI vs r_comm
    ax2.plot(x, c2_a, "o--", color="#1f77b4", lw=1.8, label="C²-Explorer Mean AoI (s)")
    ax2.plot(x, sy_a, "s-", color="#d62728", lw=2.0, label="SYNC-Explorer Mean AoI (s)")
    for xi, ya, yb in zip(x, c2_a, sy_a):
        ax2.annotate(f"{ya:.1f}", (xi, ya), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=8, color="#1f77b4")
        ax2.annotate(f"{yb:.1f}", (xi, yb), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#d62728")
    ax2.set_ylim(-5, max(max(c2_a), max(sy_a)) * 1.15)
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_ticks)
    ax2.set_xlabel("Communication Radius r_comm")
    ax2.set_ylabel("Mean Age of Information AoI (s)")
    ax2.set_title("(b) State Synchronization Latency (Mean AoI) vs. r_comm")
    ax2.legend(loc="upper right")

    fig.suptitle("Communication Radius Robustness on Open-plan Office (4 UAVs, 10 seeds)", fontsize=12, y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig3_comm_range.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_heatmap(fig_dir: Path, sens_grid):
    taus = [6, 10, 14, 18]
    betas = [0.5, 1.0, 2.0, 4.0]

    mat_t = np.zeros((len(taus), len(betas)))
    mat_l = np.zeros((len(taus), len(betas)))
    mat_a = np.zeros((len(taus), len(betas)))
    for i, tau in enumerate(taus):
        for j, b2 in enumerate(betas):
            row = sens_grid[(tau, b2)]
            mat_t[i, j] = row["t_mean"]
            mat_l[i, j] = row["l_mean"]
            mat_a[i, j] = row["a_mean"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    specs = [
        (axes[0], mat_t, "Exploration Time (s)", "YlOrRd", "{:.1f}"),
        (axes[1], mat_l, "Total Path Length (m)", "YlGnBu", "{:.1f}"),
        (axes[2], mat_a, "Mean AoI (s)", "RdPu", "{:.1f}"),
    ]
    for ax, mat, title, cmap, fmt in specs:
        im = ax.imshow(mat, cmap=cmap, aspect="auto")
        ax.set_xticks(np.arange(len(betas)))
        ax.set_xticklabels([str(b) for b in betas])
        ax.set_yticks(np.arange(len(taus)))
        ax.set_yticklabels([f"{t}s" for t in taus])
        ax.set_xlabel("Disconnected Gravity Weight β₂")
        ax.set_ylabel("Grace Window τ_grace (s)")
        ax.set_title(title)
        ax.grid(False)
        med = (mat.min() + mat.max()) / 2.0
        for i in range(len(taus)):
            for j in range(len(betas)):
                val = mat[i, j]
                txt_col = "white" if val > med else "black"
                ax.text(j, i, fmt.format(val), ha="center", va="center", color=txt_col, fontsize=9, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Hyperparameter Sensitivity Scan on Open-plan Office (4 UAVs, r_comm = 5 m, 5 seeds)", fontsize=12, y=1.02)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig4_param_heatmap.{ext}", bbox_inches="tight")
    plt.close(fig)


def main():
    ws = Path("/root/C2-Explorer")
    res_dir = ws / "results"
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    baseline, sync = load_all_trials(ws)
    print(f"Loaded valid trials: baseline={len(baseline)}, sync_explorer={len(sync)}")

    all_rows = []

    # --- Exp 1: Main benchmark ---
    exp1_pairs = {}
    for sc in ["cubicle_office", "open_plan_office", "octa_maze"]:
        for dn in [2, 3, 4]:
            c2_5 = [r for r in baseline if r["map_model"] == sc and r["drone_num"] == dn and rc_label(r["r_comm"]) == "5m"]
            sy_5 = [r for r in sync if r["experiment_group"] == "exp1_main" and r["map_model"] == sc and r["drone_num"] == dn]
            c2_inf = [r for r in baseline if r["map_model"] == sc and r["drone_num"] == dn and rc_label(r["r_comm"]) == "inf"]
            r1 = stats_row("exp1_main", "C2-Explorer (No-Sync)", sc, dn, "5m", c2_5)
            r2 = stats_row("exp1_main", "SYNC-Explorer (Ours)", sc, dn, "5m", sy_5)
            r3 = stats_row("exp1_main", "C2-Explorer (inf)", sc, dn, "inf", c2_inf)
            all_rows.extend([r1, r2, r3])
            exp1_pairs[(sc, dn)] = (r1, r2, r3)

    # --- Exp 2: Core ablation ---
    ab_rows = {}
    ab_defs = [
        ("SYNC-Explorer (Full)", [r for r in sync if r["experiment_group"] == "exp1_main" and r["map_model"] == "open_plan_office" and r["drone_num"] == 4]),
        ("No-Sync (C²-Explorer)", [r for r in baseline if r["map_model"] == "open_plan_office" and r["drone_num"] == 4 and rc_label(r["r_comm"]) == "5m"]),
        ("Hard-Rendezvous", [r for r in sync if r["experiment_group"] == "exp2_ablation" and r["method"] == "Hard-Rendezvous"]),
        ("No-Contiguity", [r for r in sync if r["experiment_group"] == "exp2_ablation" and r["method"] == "No-Contiguity"]),
    ]
    for name, recs in ab_defs:
        row = stats_row("exp2_ablation", name, "open_plan_office", 4, "5m", recs)
        all_rows.append(row)
        ab_rows[name] = row

    # --- Exp 3: Comm range robustness ---
    comm_rows = {}
    for rc_lbl in ["3m", "5m", "10m", "15m", "inf"]:
        if rc_lbl in ("5m", "inf"):
            c2_recs = [r for r in baseline if r["map_model"] == "open_plan_office" and r["drone_num"] == 4 and rc_label(r["r_comm"]) == rc_lbl]
        else:
            c2_recs = [r for r in sync if r["experiment_group"] == "exp3_comm" and r["method"] == "C2-Explorer" and rc_label(r["r_comm"]) == rc_lbl]
        if rc_lbl == "5m":
            sy_recs = [r for r in sync if r["experiment_group"] == "exp1_main" and r["map_model"] == "open_plan_office" and r["drone_num"] == 4]
        else:
            sy_recs = [r for r in sync if r["experiment_group"] == "exp3_comm" and r["method"] == "SYNC-Explorer" and rc_label(r["r_comm"]) == rc_lbl]
        rc_r1 = stats_row("exp3_comm", "C2-Explorer", "open_plan_office", 4, rc_lbl, c2_recs)
        rc_r2 = stats_row("exp3_comm", "SYNC-Explorer", "open_plan_office", 4, rc_lbl, sy_recs)
        all_rows.extend([rc_r1, rc_r2])
        comm_rows[("C2-Explorer", rc_lbl)] = rc_r1
        comm_rows[("SYNC-Explorer", rc_lbl)] = rc_r2

    # --- Exp 4: Hyperparameter sensitivity ---
    sens_grid = {}
    for tau in [6, 10, 14, 18]:
        for b2 in [0.5, 1.0, 2.0, 4.0]:
            mname = f"SYNC_tau{tau}_b2_{b2}"
            recs = [r for r in sync if r["experiment_group"] == "exp4_sensitivity" and r["method"] == mname]
            row = stats_row("exp4_sensitivity", mname, "open_plan_office", 4, "5m", recs)
            all_rows.append(row)
            sens_grid[(tau, b2)] = row

    # Write summary_tables.csv
    sum_csv = res_dir / "summary_tables.csv"
    with sum_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "exp_group", "method", "scene", "drone_num", "r_comm", "n",
            "time_mean_s", "time_std_s", "path_mean_m", "path_std_m",
            "vel_mean_mps", "vel_std_mps", "redundancy_mean_pct", "redundancy_std_pct",
            "aoi_mean_s", "aoi_std_s", "cov_mean_pct", "cov_std_pct",
        ])
        for r in all_rows:
            w.writerow([
                r["exp_group"], r["method"], r["scene"], r["drone_num"], r["r_comm"], r["n"],
                f"{r['t_mean']:.4f}", f"{r['t_std']:.4f}",
                f"{r['l_mean']:.4f}", f"{r['l_std']:.4f}",
                f"{r['v_mean']:.4f}", f"{r['v_std']:.4f}",
                f"{r['r_mean']:.4f}", f"{r['r_std']:.4f}",
                f"{r['a_mean']:.4f}", f"{r['a_std']:.4f}",
                f"{r['c_mean']:.2f}", f"{r['c_std']:.2f}",
            ])

    # Write summary_tables.md
    md = [
        "# SYNC-Explorer 全套仿真实验汇总统计表（MARSIM 实测）",
        "",
        f"- 有效采样局数：基线复现 **{len(baseline)}** 局 + SYNC-Explorer 实验套件 **{len(sync)}** 局（合计 **{len(baseline)+len(sync)}** 局）",
        "- 固定参数：Livox MID360 (`r_sense = 10 m`)，`v_max = 2.0 m/s`，`a_max = 2.0 m/s²`，`ω_max = 2.0 rad/s`，`σ_Q = 1.1`，`λ_c = 1.2`",
        "",
        "## 实验 1：主基准对比（三场景 × 2/3/4 机，每组 10 种子）",
        "",
        "| 场景 | 机数 | 方法 (r_comm) | N | 探索时间 (s) | 总路径 (m) | 平均速度 (m/s) | 重复探索率 (%) | 平均 AoI (s) | 覆盖率 (%) | 相对 C²-Explorer (5m) 提升 (时间 / 路径 / 冗余 / AoI) |",
        "| --- | :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | --- |",
    ]
    for sc in ["cubicle_office", "open_plan_office", "octa_maze"]:
        for dn in [2, 3, 4]:
            r1, r2, r3 = exp1_pairs[(sc, dn)]
            dt = pct_improve([x["exploration_time_s"] for x in r1["_raw"]], [x["exploration_time_s"] for x in r2["_raw"]])
            dl = pct_improve([x["total_path_length_m"] for x in r1["_raw"]], [x["total_path_length_m"] for x in r2["_raw"]])
            dr = pct_improve([x["redundant_exploration_ratio_pct"] for x in r1["_raw"]], [x["redundant_exploration_ratio_pct"] for x in r2["_raw"]])
            da = pct_improve([x["mean_aoi_s"] for x in r1["_raw"]], [x["mean_aoi_s"] for x in r2["_raw"]])
            imp_str = f"T {dt:+.1f}% / L {dl:+.1f}% / Red {dr:+.1f}% / AoI {da:+.1f}%"
            for idx, r in enumerate([r1, r2, r3]):
                imp_col = imp_str if idx == 1 else "—"
                md.append(
                    f"| {sc} | {dn} | {r['method']} ({r['r_comm']}) | {r['n']} | "
                    f"{r['t_mean']:.1f} ± {r['t_std']:.1f} | {r['l_mean']:.1f} ± {r['l_std']:.1f} | "
                    f"{r['v_mean']:.2f} ± {r['v_std']:.2f} | {r['r_mean']:.1f} ± {r['r_std']:.1f} | "
                    f"{r['a_mean']:.2f} ± {r['a_std']:.2f} | {r['c_mean']:.1f} | {imp_col} |"
                )

    md.extend([
        "",
        "## 实验 2：核心模块消融实验（Open-plan Office, 4 机, r_comm = 5 m, 每组 10 种子）",
        "",
        "| 变体 | N | 探索时间 (s) | 总路径 (m) | 平均速度 (m/s) | 重复探索率 (%) | 平均 AoI (s) | 覆盖率 (%) |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for name in ["SYNC-Explorer (Full)", "No-Sync (C²-Explorer)", "Hard-Rendezvous", "No-Contiguity"]:
        r = ab_rows[name]
        md.append(
            f"| {name} | {r['n']} | {r['t_mean']:.1f} ± {r['t_std']:.1f} | {r['l_mean']:.1f} ± {r['l_std']:.1f} | "
            f"{r['v_mean']:.2f} ± {r['v_std']:.2f} | {r['r_mean']:.1f} ± {r['r_std']:.1f} | "
            f"{r['a_mean']:.2f} ± {r['a_std']:.2f} | {r['c_mean']:.1f} |"
        )

    md.extend([
        "",
        "## 实验 3：通信半径鲁棒性（Open-plan Office, 4 机, 每组 10 种子）",
        "",
        "| 通信半径 | 方法 | N | 探索时间 (s) | 总路径 (m) | 平均速度 (m/s) | 重复探索率 (%) | 平均 AoI (s) | 相对基线提升 (时间 / 路径 / 冗余 / AoI) |",
        "| :---: | --- | :---: | :---: | :---: | :---: | :---: | :---: | --- |",
    ])
    for rc_lbl in ["3m", "5m", "10m", "15m", "inf"]:
        r1 = comm_rows[("C2-Explorer", rc_lbl)]
        r2 = comm_rows[("SYNC-Explorer", rc_lbl)]
        dt = pct_improve([x["exploration_time_s"] for x in r1["_raw"]], [x["exploration_time_s"] for x in r2["_raw"]])
        dl = pct_improve([x["total_path_length_m"] for x in r1["_raw"]], [x["total_path_length_m"] for x in r2["_raw"]])
        dr = pct_improve([x["redundant_exploration_ratio_pct"] for x in r1["_raw"]], [x["redundant_exploration_ratio_pct"] for x in r2["_raw"]])
        da = pct_improve([x["mean_aoi_s"] for x in r1["_raw"]], [x["mean_aoi_s"] for x in r2["_raw"]])
        md.append(
            f"| {rc_lbl} | C2-Explorer | {r1['n']} | {r1['t_mean']:.1f} ± {r1['t_std']:.1f} | {r1['l_mean']:.1f} ± {r1['l_std']:.1f} | "
            f"{r1['v_mean']:.2f} ± {r1['v_std']:.2f} | {r1['r_mean']:.1f} ± {r1['r_std']:.1f} | {r1['a_mean']:.2f} ± {r1['a_std']:.2f} | — |"
        )
        md.append(
            f"| {rc_lbl} | SYNC-Explorer | {r2['n']} | {r2['t_mean']:.1f} ± {r2['t_std']:.1f} | {r2['l_mean']:.1f} ± {r2['l_std']:.1f} | "
            f"{r2['v_mean']:.2f} ± {r2['v_std']:.2f} | {r2['r_mean']:.1f} ± {r2['r_std']:.1f} | {r2['a_mean']:.2f} ± {r2['a_std']:.2f} | "
            f"T {dt:+.1f}% / L {dl:+.1f}% / Red {dr:+.1f}% / AoI {da:+.1f}% |"
        )

    md.extend([
        "",
        "## 实验 4：超参数敏感性扫描（Open-plan Office, 4 机, r_comm = 5 m, 每组 5 种子）",
        "",
        "| τ_grace (s) | β₂ | N | 探索时间 (s) | 总路径 (m) | 重复探索率 (%) | 平均 AoI (s) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for tau in [6, 10, 14, 18]:
        for b2 in [0.5, 1.0, 2.0, 4.0]:
            r = sens_grid[(tau, b2)]
            md.append(
                f"| {tau} | {b2} | {r['n']} | {r['t_mean']:.1f} ± {r['t_std']:.1f} | {r['l_mean']:.1f} ± {r['l_std']:.1f} | "
                f"{r['r_mean']:.1f} ± {r['r_std']:.1f} | {r['a_mean']:.2f} ± {r['a_std']:.2f} |"
            )

    (res_dir / "summary_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Render all 4 figures (300 DPI PNG + PDF)
    plot_fig1_coverage(fig_dir, baseline, sync)
    plot_fig2_ablation(fig_dir, ab_rows)
    plot_fig3_comm_range(fig_dir, comm_rows)
    plot_fig4_heatmap(fig_dir, sens_grid)
    print(f"Generated summary_tables.md, summary_tables.csv, and 4 figures in {fig_dir}")


if __name__ == "__main__":
    main()
