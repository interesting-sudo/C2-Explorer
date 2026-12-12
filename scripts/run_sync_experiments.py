#!/usr/bin/env python3
"""
Phase 4 Experiment Suite Runner for SYNC-Explorer (`feat/sync-explorer`).
Runs all 4 experiment groups and saves isolated results under results/sync_explorer/:
  - Exp 1 (Main benchmark): SYNC-Explorer across 3 scenes x {2,3,4} UAVs x r_comm=5m x 10 seeds (90 trials)
  - Exp 2 (Ablation): Hard-Rendezvous & No-Contiguity on open_plan_office N=4 r_comm=5m x 10 seeds (20 trials)
  - Exp 3 (Comm range robustness): open_plan_office N=4 across r_comm in {3,10,15,9999}m (70 trials)
  - Exp 4 (Sensitivity): open_plan_office N=4 r_comm=5m across tau_grace in {6,10,14,18} x beta2 in {0.5,1.0,2.0,4.0} x 5 seeds (80 trials)
Total: 260 trials (reuses baseline_repro C2-Explorer 5m & inf data without duplicating).
"""

import argparse
import csv
import json
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from run_headless_sim import run_single_trial


def build_task_list():
    tasks = []

    # Exp 1: Main Benchmark — SYNC-Explorer (Ours) at r_comm = 5.0 m
    for scene in ["open_plan_office", "cubicle_office", "octa_maze"]:
        for dn in [4, 3, 2]:
            for seed in range(10):
                tasks.append({
                    "group": "exp1_main",
                    "method": "SYNC-Explorer",
                    "scene": scene,
                    "drones": dn,
                    "r_comm": 5.0,
                    "seed": seed,
                    "tag": f"exp1_SYNC-Explorer_{scene}_N{dn}_r5m_s{seed:02d}",
                    "params": {"sync/enable": True},
                })

    # Exp 2: Core Ablation on open_plan_office, N=4, r_comm=5.0 m
    # (SYNC-Explorer Full = exp1 open_plan_office N=4 r5m; No-Sync = baseline_repro)
    for seed in range(10):
        tasks.append({
            "group": "exp2_ablation",
            "method": "Hard-Rendezvous",
            "scene": "open_plan_office",
            "drones": 4,
            "r_comm": 5.0,
            "seed": seed,
            "tag": f"exp2_Hard-Rendezvous_open_plan_office_N4_r5m_s{seed:02d}",
            "params": {"sync/enable": True, "sync/hard_rendezvous": True},
        })
        tasks.append({
            "group": "exp2_ablation",
            "method": "No-Contiguity",
            "scene": "open_plan_office",
            "drones": 4,
            "r_comm": 5.0,
            "seed": seed,
            "tag": f"exp2_No-Contiguity_open_plan_office_N4_r5m_s{seed:02d}",
            "params": {"sync/enable": True, "sync/no_contiguity": True},
        })

    # Exp 3: Comm Range Robustness on open_plan_office, N=4
    # C2-Explorer for {3, 10, 15} (5 and 9999 in baseline_repro); SYNC-Explorer for {3, 10, 15, 9999}
    for rc in [3.0, 10.0, 15.0]:
        rc_lbl = f"{int(rc)}m"
        for seed in range(10):
            tasks.append({
                "group": "exp3_comm",
                "method": "C2-Explorer",
                "scene": "open_plan_office",
                "drones": 4,
                "r_comm": rc,
                "seed": seed,
                "tag": f"exp3_C2-Explorer_open_plan_office_N4_r{rc_lbl}_s{seed:02d}",
                "params": {"sync/enable": False},
            })
            tasks.append({
                "group": "exp3_comm",
                "method": "SYNC-Explorer",
                "scene": "open_plan_office",
                "drones": 4,
                "r_comm": rc,
                "seed": seed,
                "tag": f"exp3_SYNC-Explorer_open_plan_office_N4_r{rc_lbl}_s{seed:02d}",
                "params": {"sync/enable": True},
            })
    for seed in range(10):
        tasks.append({
            "group": "exp3_comm",
            "method": "SYNC-Explorer",
            "scene": "open_plan_office",
            "drones": 4,
            "r_comm": 9999.0,
            "seed": seed,
            "tag": f"exp3_SYNC-Explorer_open_plan_office_N4_rinf_s{seed:02d}",
            "params": {"sync/enable": True},
        })

    # Exp 4: Hyperparameter Sensitivity on open_plan_office, N=4, r_comm=5.0 m
    for tau in [6.0, 10.0, 14.0, 18.0]:
        for b2 in [0.5, 1.0, 2.0, 4.0]:
            for seed in range(5):
                tasks.append({
                    "group": "exp4_sensitivity",
                    "method": f"SYNC_tau{int(tau)}_b2_{b2}",
                    "scene": "open_plan_office",
                    "drones": 4,
                    "r_comm": 5.0,
                    "seed": seed,
                    "tag": f"exp4_tau{int(tau)}_b2_{b2}_s{seed:02d}",
                    "params": {
                        "sync/enable": True,
                        "sync/tau_grace": tau,
                        "sync/beta2": b2,
                    },
                })
    return tasks


def aggregate_sync_raw(out_dir: Path):
    trials_dir = out_dir / "trials"
    records = []
    for jf in sorted(trials_dir.glob("*.json")):
        try:
            r = json.loads(jf.read_text(encoding="utf-8"))
            if r.get("exploration_time_s", 0.0) >= 2.0 and r.get("final_coverage_pct", 0.0) >= 30.0:
                r["_tag"] = jf.stem
                records.append(r)
        except Exception:
            pass
    if not records:
        return
    raw_csv = out_dir / "sync_raw.csv"
    fieldnames = [
        "tag", "experiment_group", "method", "scene", "drone_num", "r_comm",
        "seed", "completed", "exploration_time_s", "total_path_length_m",
        "avg_velocity_mps", "redundant_exploration_ratio_pct", "mean_aoi_s",
        "final_coverage_pct", "coverage_timeseries",
    ]
    with raw_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in records:
            w.writerow({
                "tag": r["_tag"],
                "experiment_group": r["experiment_group"],
                "method": r["method"],
                "scene": r["map_model"],
                "drone_num": r["drone_num"],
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
            })


def main():
    parser = argparse.ArgumentParser(description="Run SYNC-Explorer 4-group experiments.")
    parser.add_argument("--ws", default="/root/C2-Explorer")
    parser.add_argument("--out-dir", default="/root/C2-Explorer/results/sync_explorer")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--base-port", type=int, default=11600)
    parser.add_argument("--max-duration", type=float, default=220.0)
    args = parser.parse_args()

    ws_root = Path(args.ws)
    out_dir = Path(args.out_dir)
    trials_dir = out_dir / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)

    all_tasks = build_task_list()
    pending = []
    for t in all_tasks:
        jf = trials_dir / f"{t['tag']}.json"
        if jf.exists():
            try:
                d = json.loads(jf.read_text(encoding="utf-8"))
                if d.get("exploration_time_s", 0.0) >= 2.0 and d.get("final_coverage_pct", 0.0) >= 30.0:
                    continue
            except Exception:
                pass
        pending.append(t)

    print(f"[SYNC_EXP] Total={len(all_tasks)}, remaining={len(pending)} (workers={args.workers})", flush=True)

    port_q = queue.Queue()
    for i in range(args.workers):
        port_q.put(args.base_port + i * 10)

    lock = threading.Lock()
    done_cnt = 0
    t0 = time.time()

    def worker(t):
        nonlocal done_cnt
        port = port_q.get()
        jf = trials_dir / f"{t['tag']}.json"
        try:
            ok = False
            for attempt in range(2):
                if jf.exists():
                    jf.unlink()
                ok_run, res = run_single_trial(
                    ws_root=ws_root,
                    scene=t["scene"],
                    drone_num=t["drones"],
                    r_comm=t["r_comm"],
                    method_name=t["method"],
                    experiment_group=t["group"],
                    seed=t["seed"],
                    output_json=jf,
                    output_csv=None,
                    ros_port=port + attempt,
                    use_gpu=False,
                    max_duration_s=args.max_duration,
                    extra_params=t["params"],
                )
                if ok_run and res and res.get("exploration_time_s", 0.0) >= 2.0 and res.get("final_coverage_pct", 0.0) >= 30.0:
                    ok = True
                    break
                time.sleep(2.0)
            with lock:
                done_cnt += 1
                elapsed = (time.time() - t0) / 60.0
                print(f"[PROGRESS] {done_cnt}/{len(pending)} done ({elapsed:.1f} min elapsed)", flush=True)
                if done_cnt % 10 == 0:
                    aggregate_sync_raw(out_dir)
            return ok
        finally:
            port_q.put(port)

    if pending:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(worker, t) for t in pending]
            for f in as_completed(futs):
                f.result()

    aggregate_sync_raw(out_dir)
    print("[SYNC_EXP] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
