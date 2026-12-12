#!/usr/bin/env python3
"""
Headless single-run & parallel-batch launcher for C2-Explorer / SYNC-Explorer.
Generates a completely isolated per-trial launch configuration (isolated ROS_MASTER_URI,
ROS_LOG_DIR, and LKH solver working directory) so multiple trials can run concurrently
on a multi-core server without file or port collisions.
"""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path


def parse_drone_spawns(scene_launch_path: Path):
    """Extract per-drone (init_x, init_y, init_z, init_yaw) from original <scene>.launch."""
    text = scene_launch_path.read_text(encoding="utf-8")
    spawns = {}
    # Match each <group ns="quad_K" ...> ... </group>
    group_pattern = re.compile(
        r'<group\s+ns="quad_(\d+)"[^>]*>(.*?)</group>', re.DOTALL
    )
    arg_pattern = re.compile(r'<arg\s+name="(init_[xyz]|init_yaw)"\s+value="([^"]+)"')
    for m in group_pattern.finditer(text):
        did = int(m.group(1))
        body = m.group(2)
        vals = {"init_x": "0.0", "init_y": "0.0", "init_z": "1.0", "init_yaw": "0.0"}
        for am in arg_pattern.finditer(body):
            vals[am.group(1)] = am.group(2)
        spawns[did] = vals
    return spawns


def generate_isolated_launch(
    ws_root: Path,
    run_dir: Path,
    scene: str,
    drone_num: int,
    r_comm: float,
    method_name: str,
    experiment_group: str,
    seed: int,
    output_json: Path,
    output_csv: Path,
    use_gpu: bool = False,
    max_duration_s: float = 220.0,
    extra_params: dict = None,
) -> Path:
    """Create self-contained headless.launch with isolated LKH dir and extra params."""
    extra_params = extra_params or {}
    expl_pkg = ws_root / "src" / "swarm_exploration" / "exploration_manager"
    scene_launch = expl_pkg / "launch" / f"{scene}.launch"
    if not scene_launch.exists():
        raise FileNotFoundError(f"Scene launch not found: {scene_launch}")

    spawns = parse_drone_spawns(scene_launch)
    map_yaml = expl_pkg / "config" / "maps" / f"{scene}.yaml"
    pcd_file = ws_root / "src" / "MARSIM" / "map_generator" / "resource" / f"{scene}.pcd"

    lkh_dir = run_dir / "lkh_res"
    lkh_dir.mkdir(parents=True, exist_ok=True)
    orig_mtsp_res = ws_root / "src" / "swarm_exploration" / "utils" / "lkh_mtsp_solver" / "resource"
    if orig_mtsp_res.exists():
        for item in orig_mtsp_res.iterdir():
            if item.is_file():
                shutil.copy2(item, lkh_dir / item.name)

    # Read single_drone_planner.xml as template for per-drone exploration_node params
    planner_xml = (expl_pkg / "launch" / "single_drone_planner.xml").read_text(encoding="utf-8")

    # Replace hardcoded mtsp/tsp dirs & connection_threshold & lkh seed
    planner_body = planner_xml
    # Strip outer <launch> ... </launch>
    planner_body = re.sub(r"^\s*<launch>", "", planner_body, count=1)
    planner_body = re.sub(r"</launch>\s*$", "", planner_body, count=1)
    # Remove <arg .../> declarations from planner_body since we inline values per drone
    planner_body = re.sub(r'^\s*<arg\s+name="[^"]+"[^/]*/>\s*$', "", planner_body, flags=re.MULTILINE)

    extra_param_xml = ""
    for k, v in extra_params.items():
        if isinstance(v, bool):
            ptype = "bool"
            pval = "true" if v else "false"
        elif isinstance(v, int):
            ptype = "int"
            pval = str(v)
        elif isinstance(v, float):
            ptype = "double"
            pval = f"{v:.6f}"
        else:
            ptype = "string"
            pval = str(v)
        extra_param_xml += f'    <param name="{k}" value="{pval}" type="{ptype}"/>\n'

    colors = [
        (1.0, 0.0, 0.0),
        (0.55, 0.27, 0.007),
        (0.0, 0.5, 0.0),
        (0.0, 0.0, 0.7),
        (0.6, 0.0, 0.8),
        (0.0, 0.8, 0.8),
    ]

    drones_xml = []
    for did in range(1, drone_num + 1):
        sp = spawns.get(did, {"init_x": "0.0", "init_y": "0.0", "init_z": "1.0", "init_yaw": "0.0"})
        cr, cg, cb = colors[(did - 1) % len(colors)]

        d_planner = planner_body
        d_planner = d_planner.replace("$(arg drone_id)", str(did))
        d_planner = d_planner.replace("$(arg drone_num)", str(drone_num))
        d_planner = d_planner.replace("$(arg odometry_topic)", f"/lidar_slam/odom_{did}")
        d_planner = d_planner.replace("$(arg sensor_pose_topic)", "pcl_render_node/sensor_pose")
        d_planner = d_planner.replace("$(arg depth_topic)", "pcl_render_node/depth")
        d_planner = d_planner.replace("$(arg cloud_topic)", "pcl_render_node/cloud")
        d_planner = d_planner.replace("$(arg max_vel)", "2.0")
        d_planner = d_planner.replace("$(arg max_acc)", "2.0")
        d_planner = d_planner.replace("$(eval 1.0 * arg('max_vel'))", "2.0")
        d_planner = d_planner.replace("$(eval 1.0 * arg('max_acc'))", "2.0")
        d_planner = d_planner.replace("$(arg lidar_pitch)", "0.0")
        d_planner = d_planner.replace("$(arg simulation)", "true")
        d_planner = d_planner.replace("$(arg map_model)", scene)
        d_planner = d_planner.replace("$(arg color_r)", str(cr))
        d_planner = d_planner.replace("$(arg color_g)", str(cg))
        d_planner = d_planner.replace("$(arg color_b)", str(cb))
        d_planner = d_planner.replace("$(find lkh_tsp_solver)/resource", str(lkh_dir))
        d_planner = d_planner.replace("$(find lkh_mtsp_solver)/resource", str(lkh_dir))
        d_planner = re.sub(
            r'<param\s+name="communication/connection_threshold"\s+value="[^"]+"\s+type="double"\s*/>',
            f'<param name="communication/connection_threshold" value="{r_comm:.3f}" type="double"/>',
            d_planner,
        )
        # Inject extra params inside exploration_node before </node>
        first_close_idx = d_planner.find("</node>")
        if first_close_idx != -1 and extra_param_xml:
            d_planner = (
                d_planner[:first_close_idx]
                + "\n"
                + extra_param_xml
                + d_planner[first_close_idx:]
            )
        # Silence verbose stdout in headless batch runs
        d_planner = d_planner.replace('output="screen"', 'output="log"')

        render_exec = "opengl_render_node" if use_gpu else "pcl_render_node"
        drone_block = f"""
  <group ns="quad_{did}">
    {d_planner}

    <node pkg="plan_manage" name="traj_server_{did}" type="traj_server" output="log">
      <remap from="/odom_world" to="/lidar_slam/odom_{did}"/>
      <remap from="/position_cmd" to="planning/pos_cmd_{did}"/>
      <remap from="planning/bspline" to="/planning/bspline_{did}" />
      <remap from="planning/replan" to="/planning/replan_{did}" />
      <remap from="planning/new" to="/planning/new_{did}" />
      <param name="traj_server/time_forward" value="1.5" type="double"/>
      <param name="traj_server/pub_traj_id" value="4" type="int"/>
      <param name="traj_server/pub_traj_vel_id" value="4" type="int"/>
      <param name="traj_server/drone_id" value="{did}" type="int"/>
      <param name="traj_server/drone_num" value="{drone_num}" type="int"/>
      <param name="traj_server/max_vel" value="2.0" type="double"/>
      <param name="perception_utils/lidar_pitch" value="0.0" />
      <param name="perception_utils/lidar_top_angle" value="{38 * 3.1415926 / 180.0}" type="double"/>
      <param name="perception_utils/lidar_bottom_angle" value="{8 * 3.1415926 / 180.0}" type="double"/>
      <param name="perception_utils/lidar_left_angle" value="{60 * 3.1415926 / 180.0}" type="double"/>
      <param name="perception_utils/lidar_right_angle" value="{60 * 3.1415926 / 180.0}" type="double"/>
      <param name="perception_utils/lidar_max_dist" value="22.0" type="double"/>
      <param name="perception_utils/lidar_vis_dist" value="1.0" type="double"/>
    </node>

    <node pkg="mars_drone_sim" name="quadrotor_dynamics" type="quadrotor_dynamics_node" output="log">
      <remap from="~odom" to="/lidar_slam/odom_{did}"/>
      <remap from="~cmd_RPM" to="cmdRPM"/>
      <remap from="~imu" to="imu"/>
      <param name="mass" value="1.9"/>
      <param name="simulation_rate" value="200"/>
      <param name="quadrotor_name" value="quad_{did}"/>
      <param name="init_state_x" value="{sp['init_x']}"/>
      <param name="init_state_y" value="{sp['init_y']}"/>
      <param name="init_state_z" value="{sp['init_z']}"/>
    </node>

    <node pkg="cascade_pid" name="cascadePID_node" type="cascade_pid_node" output="log">
      <param name="drone_id" value="{did}"/>
      <remap from="~odom" to="/lidar_slam/odom_{did}"/>
      <remap from="~cmd_RPM" to="cmdRPM"/>
      <remap from="~cmd_pose" to="pos_cmd"/>
      <remap from="~position_cmd" to="planning/pos_cmd_{did}"/>
      <param name="controller_rate" value="200"/>
      <param name="quadrotor_name" value="quad_{did}"/>
      <param name="init_state_x" value="{sp['init_x']}"/>
      <param name="init_state_y" value="{sp['init_y']}"/>
      <param name="init_state_z" value="{sp['init_z']}"/>
      <param name="init_state_yaw" value="{sp['init_yaw']}"/>
      <param name="angle_stable_time" value="0.5"/>
      <param name="damping_ratio" value="1.0"/>
    </node>

    <node pkg="local_sensing_node" type="{render_exec}" name="pcl_render_node" output="log">
      <remap from="~global_map" to="/map_generator/global_cloud"/>
      <remap from="~odometry" to="/lidar_slam/odom_{did}"/>
      <param name="drone_id" value="{did}"/>
      <param name="quadrotor_name" value="quad_{did}"/>
      <param name="drone_num" value="{drone_num}"/>
      <param name="is_360lidar" value="1"/>
      <param name="sensing_horizon" value="55.0"/>
      <param name="sensing_rate" value="10.0"/>
      <param name="estimation_rate" value="10.0"/>
      <param name="polar_resolution" value="0.20"/>
      <param name="yaw_fov" value="360.0"/>
      <param name="vertical_fov" value="90.0"/>
      <param name="min_raylength" value="1.0"/>
      <param name="livox_linestep" value="1.4"/>
      <param name="curvature_limit" value="100.0"/>
      <param name="hash_cubesize" value="5.0"/>
      <param name="use_avia_pattern" value="0"/>
      <param name="use_vlp32_pattern" value="0"/>
      <param name="use_minicf_pattern" value="1"/>
      <param name="lidar_pitch" value="0.0"/>
      <param name="downsample_res" value="0.1"/>
      <param name="dynobj_enable" value="0"/>
      <param name="use_uav_extra_model" value="1"/>
      <param name="collisioncheck_enable" value="0"/>
      <param name="output_pcd" value="0"/>
    </node>
  </group>
"""
        drones_xml.append(drone_block)

    full_launch = f"""<launch>
  <node pkg="map_generator" name="map_pub" type="map_pub" output="log" args="{pcd_file}">
    <param name="add_boundary" value="1" />
    <param name="is_bridge" value="0" />
    <param name="downsample_res" value="0.1" />
    <param name="map_offset_x" value="0.0" />
    <param name="map_offset_y" value="0.0" />
    <param name="map_offset_z" value="0.0" />
  </node>

  {''.join(drones_xml)}

  <node pkg="eval_metrics" name="eval_monitor" type="eval_monitor_node" output="screen" required="true">
    <rosparam command="load" file="{map_yaml}" />
    <param name="drone_num" value="{drone_num}" type="int"/>
    <param name="r_comm" value="{r_comm:.3f}" type="double"/>
    <param name="map_model" value="{scene}" type="string"/>
    <param name="method_name" value="{method_name}" type="string"/>
    <param name="experiment_group" value="{experiment_group}" type="string"/>
    <param name="seed" value="{seed}" type="int"/>
    <param name="max_duration_s" value="{max_duration_s:.1f}" type="double"/>
    <param name="pre_trigger_wait_s" value="6.0" type="double"/>
    <param name="output_json" value="{output_json}" type="string"/>
    <param name="output_csv" value="{output_csv}" type="string"/>
  </node>
</launch>
"""
    launch_path = run_dir / "headless.launch"
    launch_path.write_text(full_launch, encoding="utf-8")
    return launch_path


def run_single_trial(
    ws_root: Path,
    scene: str,
    drone_num: int,
    r_comm: float,
    method_name: str,
    experiment_group: str,
    seed: int,
    output_json: Path,
    output_csv: Path,
    ros_port: int = 11311,
    use_gpu: bool = False,
    max_duration_s: float = 220.0,
    extra_params: dict = None,
    keep_tmp: bool = False,
):
    output_json.parent.mkdir(parents=True, exist_ok=True)
    if output_csv:
        output_csv.parent.mkdir(parents=True, exist_ok=True)

    run_dir = Path(tempfile.mkdtemp(prefix=f"c2_sim_p{ros_port}_s{seed}_"))
    ros_log_dir = run_dir / "ros_logs"
    ros_log_dir.mkdir(parents=True, exist_ok=True)

    try:
        launch_path = generate_isolated_launch(
            ws_root=ws_root,
            run_dir=run_dir,
            scene=scene,
            drone_num=drone_num,
            r_comm=r_comm,
            method_name=method_name,
            experiment_group=experiment_group,
            seed=seed,
            output_json=output_json,
            output_csv=output_csv if output_csv else Path(""),
            use_gpu=use_gpu,
            max_duration_s=max_duration_s,
            extra_params=extra_params,
        )

        setup_bash = ws_root / "devel" / "setup.bash"
        cmd_prefix = "xvfb-run -a " if use_gpu else ""
        bash_cmd = (
            f"export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin; "
            f"unset PYTHONPATH CONDA_PREFIX CONDA_DEFAULT_ENV; "
            f"source {setup_bash}; "
            f"export ROS_MASTER_URI=http://127.0.0.1:{ros_port}; "
            f"export ROS_HOSTNAME=127.0.0.1; "
            f"export ROS_LOG_DIR={ros_log_dir}; "
            f"exec {cmd_prefix}roslaunch -p {ros_port} {launch_path}"
        )

        wall_timeout = max_duration_s + 55.0
        t0 = time.time()
        proc = subprocess.Popen(
            ["/bin/bash", "-c", bash_cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            preexec_fn=os.setsid,
        )
        try:
            stdout_data, _ = proc.communicate(timeout=wall_timeout)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            stdout_data, _ = proc.communicate()
            print(f"[WARN] Wall timeout on {method_name} {scene} N={drone_num} seed={seed}")

        # Ensure any lingering child processes in group are cleaned up
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass

        dt_wall = time.time() - t0
        if output_json.exists():
            res = json.loads(output_json.read_text(encoding="utf-8"))
            print(
                f"[OK {dt_wall:.1f}s] {method_name} | {scene} | N={drone_num} | r={r_comm} | seed={seed} -> "
                f"T={res['exploration_time_s']:.2f}s, L={res['total_path_length_m']:.1f}m, "
                f"V={res['avg_velocity_mps']:.2f}m/s, Red={res['redundant_exploration_ratio_pct']:.1f}%, "
                f"AoI={res['mean_aoi_s']:.2f}s, Cov={res['final_coverage_pct']:.1f}%",
                flush=True,
            )
            return True, res
        else:
            print(
                f"[FAIL {dt_wall:.1f}s] No JSON output for {method_name} {scene} N={drone_num} seed={seed}\n"
                f"Last output:\n{stdout_data[-1200:] if stdout_data else ''}",
                flush=True,
            )
            return False, None
    finally:
        if not keep_tmp and run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description="Run single headless C2/SYNC-Explorer simulation.")
    parser.add_argument("--ws", default="/root/C2-Explorer", help="Catkin workspace root")
    parser.add_argument("--scene", default="open_plan_office", choices=["open_plan_office", "cubicle_office", "octa_maze"])
    parser.add_argument("--drones", type=int, default=4)
    parser.add_argument("--r-comm", type=float, default=5.0)
    parser.add_argument("--method", default="C2-Explorer")
    parser.add_argument("--group", default="baseline_repro")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=11321)
    parser.add_argument("--use-gpu", action="store_true")
    parser.add_argument("--max-duration", type=float, default=220.0)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-csv", default="")
    parser.add_argument("--param", action="append", default=[], help="Extra key=val ROS param")
    parser.add_argument("--keep-tmp", action="store_true")
    args = parser.parse_args()

    extra = {}
    for kv in args.param:
        k, v = kv.split("=", 1)
        if v.lower() in ("true", "false"):
            extra[k] = v.lower() == "true"
        else:
            try:
                extra[k] = int(v)
            except ValueError:
                try:
                    extra[k] = float(v)
                except ValueError:
                    extra[k] = v

    ok, _ = run_single_trial(
        ws_root=Path(args.ws),
        scene=args.scene,
        drone_num=args.drones,
        r_comm=args.r_comm,
        method_name=args.method,
        experiment_group=args.group,
        seed=args.seed,
        output_json=Path(args.out_json),
        output_csv=Path(args.out_csv) if args.out_csv else None,
        ros_port=args.port,
        use_gpu=args.use_gpu,
        max_duration_s=args.max_duration,
        extra_params=extra,
        keep_tmp=args.keep_tmp,
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
