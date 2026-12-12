#!/usr/bin/env python3
"""
Phase 1.4 Automated Baseline Reproduction Runner & Summary Generator.
Runs C2-Explorer across:
  - 3 scenes: cubicle_office, open_plan_office, octa_maze
  - 3 fleet sizes: 2, 3, 4 UAVs
  - 2 comm ranges: 5.0 m and inf (9999.0 m)
  - 10 random seeds per configuration (180 trials total)
Supports multi-process parallelism with isolated ROS masters and automatic resume.
"""

import argparse
import csv
import json
import math
import os
import queue
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from run_headless_sim import run_single_trial

PAPER_REF = {
    ("cubicle_office", 2, "5m"): (73.1, 4.9, 253.1, 14.4, 1.85),
    ("cubicle_office", 3, "5m"): (58.8, 5.6, 280.2, 11.4, 1.84),
    ("cubicle_office", 4, "5m"): (50.9, 4.2, 301.7, 14.9, 1.82),
    ("open_plan_office", 2, "5m"): (67.3, 6.7, 214.5, 24.1, 1.81),
    ("open_plan_office", 3, "5m"): (53.8, 2.9, 226.9, 9.0, 1.81),
    ("open_plan_office", 4, "5m"): (43.0, 2.0, 243.9, 8.2, 1.82),
    ("open_plan_office", 4, "inf"): (30.0, 0.0, 214.7, 0.0, 1.82),
    ("octa_maze", 2, "5m"): (89.5, 2.7, 282.7, 21.4, 1.70),
    ("octa_maze", 3, "5m"): (72.5, 3.8, 304.6, 44.6, 1.72),
    ("octa_maze", 4, "5m"): (52.8, 7.1, 324.2, 32.9, 1.70),
}


def mean_std(vals):
    if not vals:
        return 0.0, 0.0
    if len(vals) == 1:
        return vals[0], 0.0
    return statistics.mean(vals), statistics.stdev(vals)


def aggregate_results(out_dir: Path):
    trials_dir = out_dir / "trials"
    records = []
    for jf in sorted(trials_dir.glob("*.json")):
        try:
            records.append(json.loads(jf.read_text(encoding="utf-8")))
        except Exception as e:
            print(f"[WARN] Skipping corrupt JSON {jf}: {e}")

    if not records:
        print("[WARN] No trial records found to aggregate.")
        return

    raw_csv = out_dir / "baseline_raw.csv"
    fieldnames = [
        "method",
        "scene",
        "drone_num",
        "r_comm_label",
        "r_comm",
        "seed",
        "completed",
        "exploration_time_s",
        "total_path_length_m",
        "avg_velocity_mps",
        "redundant_exploration_ratio_pct",
        "mean_aoi_s",
        "final_coverage_pct",
        "coverage_timeseries",
    ]
    with raw_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            r_label = "inf" if r["r_comm"] >= 9000.0 else f"{int(r['r_comm'])}m"
            writer.writerow(
                {
                    "method": r["method"],
                    "scene": r["map_model"],
                    "drone_num": r["drone_num"],
                    "r_comm_label": r_label,
                    "r_comm": r["r_comm"],
                    "seed": r["seed"],
                    "completed": int(bool(r.get("completed", True))),
                    "exploration_time_s": f"{r['exploration_time_s']:.4f}",
                    "total_path_length_m": f"{r['total_path_length_m']:.4f}",
                    "avg_velocity_mps": f"{r['avg_velocity_mps']:.4f}",
                    "redundant_exploration_ratio_pct": f"{r['redundant_exploration_ratio_pct']:.4f}",
                    "mean_aoi_s": f"{r['mean_aoi_s']:.4f}",
                    "final_coverage_pct": f"{r.get('final_coverage_pct', 100.0):.2f}",
                    "coverage_timeseries": json.dumps(r["coverage_timeseries"]),
                }
            )

    # Group by (method, scene, drone_num, r_label)
    groups = {}
    for r in records:
        r_label = "inf" if r["r_comm"] >= 9000.0 else f"{int(r['r_comm'])}m"
        key = (r["method"], r["map_model"], int(r["drone_num"]), r_label)
        groups.setdefault(key, []).append(r)

    sum_csv = out_dir / "baseline_summary.csv"
    with sum_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "method",
                "scene",
                "drone_num",
                "r_comm",
                "n_trials",
                "time_mean_s",
                "time_std_s",
                "path_mean_m",
                "path_std_m",
                "vel_mean_mps",
                "vel_std_mps",
                "redund_mean_pct",
                "redund_std_pct",
                "aoi_mean_s",
                "aoi_std_s",
            ]
        )
        for key in sorted(groups.keys()):
            rs = groups[key]
            tm, ts = mean_std([x["exploration_time_s"] for x in rs])
            pm, ps = mean_std([x["total_path_length_m"] for x in rs])
            vm, vs = mean_std([x["avg_velocity_mps"] for x in rs])
            rm, rs_std = mean_std([x["redundant_exploration_ratio_pct"] for x in rs])
            am, as_std = mean_std([x["mean_aoi_s"] for x in rs])
            w.writerow(
                [
                    key[0],
                    key[1],
                    key[2],
                    key[3],
                    len(rs),
                    f"{tm:.2f}",
                    f"{ts:.2f}",
                    f"{pm:.2f}",
                    f"{ps:.2f}",
                    f"{vm:.2f}",
                    f"{vs:.2f}",
                    f"{rm:.2f}",
                    f"{rs_std:.2f}",
                    f"{am:.2f}",
                    f"{as_std:.2f}",
                ]
            )

    # Markdown summary report
    md_lines = [
        "# C²-Explorer 原论文基准实验复现汇总报告 (`repro/c2-explorer-baseline`)\n",
        f"- 总完成局数：**{len(records)}** 局\n",
        "- 传感器与动力学参数：Livox MID360 (`r_sense = 10 m`)，`v_max = 2.0 m/s`，`a_max = 2.0 m/s²`，`ω_max = 2.0 rad/s`\n",
        "\n## 复现结果与原论文指标对照表（均值 ± 标准差）\n",
        "| 场景 | 无人机数 | 通信半径 | 样本数 | 复现探索时间 (s) | 原文参考时间 (s) | 复现总路径 (m) | 原文参考路径 (m) | 平均速度 (m/s) | 重复探索率 (%) | 平均 AoI (s) |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    scene_order = ["cubicle_office", "open_plan_office", "octa_maze"]
    for sc in scene_order:
        for dn in [2, 3, 4]:
            for rl in ["5m", "inf"]:
                key = ("C2-Explorer", sc, dn, rl)
                if key not in groups:
                    continue
                rs = groups[key]
                tm, ts = mean_std([x["exploration_time_s"] for x in rs])
                pm, ps = mean_std([x["total_path_length_m"] for x in rs])
                vm, vs = mean_std([x["avg_velocity_mps"] for x in rs])
                rm, rs_std = mean_std([x["redundant_exploration_ratio_pct"] for x in rs])
                am, as_std = mean_std([x["mean_aoi_s"] for x in rs])
                ref = PAPER_REF.get((sc, dn, rl))
                ref_t = f"{ref[0]:.1f}" + (f" ± {ref[1]:.1f}" if ref[1] > 0 else "") if ref else "—"
                ref_p = f"{ref[2]:.1f}" + (f" ± {ref[3]:.1f}" if ref[3] > 0 else "") if ref else "—"
                r_disp = "∞" if rl == "inf" else "5 m"
                md_lines.append(
                    f"| {sc} | {dn} | {r_disp} | {len(rs)} | "
                    f"{tm:.1f} ± {ts:.1f} | {ref_t} | "
                    f"{pm:.1f} ± {ps:.1f} | {ref_p} | "
                    f"{vm:.2f} ± {vs:.2f} | {rm:.1f} ± {rs_std:.1f} | {am:.2f} ± {as_std:.2f} |"
                )

    (out_dir / "baseline_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[SUMMARY] Wrote {raw_csv}, {sum_csv}, and {out_dir / 'baseline_summary.md'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ws", default="/root/C2-Explorer")
    parser.add_argument("--out-dir", default="/root/C2-Explorer/results/baseline_repro")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--scenes", nargs="+", default=["open_plan_office", "cubicle_office", "octa_maze"])
    parser.add_argument("--drones", nargs="+", type=int, default=[2, 3, 4])
    parser.add_argument("--r-comms", nargs="+", type=float, default=[5.0, 9999.0])
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--max-duration", type=float, default=200.0)
    args = parser.parse_args()

    ws_root = Path(args.ws)
    out_dir = Path(args.out_dir)
    trials_dir = out_dir / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for scene in args.scenes:
        for dn in args.drones:
            for rc in args.r_comms:
                r_tag = "inf" if rc >= 9000.0 else f"{int(rc)}m"
                for seed in range(args.seeds):
                    out_json = trials_dir / f"C2-Explorer_{scene}_N{dn}_r{r_tag}_s{seed:02d}.json"
                    if out_json.exists():
                        continue
                    tasks.append((scene, dn, rc, r_tag, seed, out_json))

    print(f"[BATCH] Total remaining baseline trials to run: {len(tasks)} (workers={args.workers})", flush=True)

    port_queue = queue.Queue()
    for w in range(args.workers):
        port_queue.put(11400 + w * 10)

    completed_cnt = 0
    lock = threading.Lock()
    t_batch_start = time.time()

    def worker_fn(task_tuple):
        nonlocal completed_cnt
        scene, dn, rc, r_tag, seed, out_json = task_tuple
        port = port_queue.get()
        try:
            # Stagger slightly to avoid simultaneous roscore startup burst
            ok, res = run_single_trial(
                ws_root=ws_root,
                scene=scene,
                drone_num=dn,
                r_comm=rc,
                method_name="C2-Explorer",
                experiment_group="baseline_repro",
                seed=seed,
                output_json=out_json,
                output_csv=None,
                ros_port=port,
                use_gpu=args.use_gpu,
                max_duration_s=args.max_duration,
            )
            if not ok or not res or res.get("exploration_time_s", 0.0) < 2.0 or res.get("final_coverage_pct", 0.0) < 30.0:
                if out_json.exists():
                    out_json.unlink()
                # Retry once on transient ROS startup glitch
                time.sleep(2.0)
                ok, res = run_single_trial(
                    ws_root=ws_root,
                    scene=scene,
                    drone_num=dn,
                    r_comm=rc,
                    method_name="C2-Explorer",
                    experiment_group="baseline_repro",
                    seed=seed,
                    output_json=out_json,
                    output_csv=None,
                    ros_port=port + 1,
                    use_gpu=args.use_gpu,
                    max_duration_s=args.max_duration,
                )
            with lock:
                completed_cnt += 1
                elapsed = time.time() - t_batch_start
                print(
                    f"[PROGRESS] {completed_cnt}/{len(tasks)} done ({elapsed/60.0:.1f} min elapsed)",
                    flush=True,
                )
                if completed_cnt % 10 == 0:
                    aggregate_results(out_dir)
            return ok
        finally:
            port_queue.put(port)

    if tasks:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(worker_fn, t) for t in tasks]
            for fut in as_completed(futures):
                fut.result()

    aggregate_results(out_dir)


if __name__ == "__main__":
    main()
