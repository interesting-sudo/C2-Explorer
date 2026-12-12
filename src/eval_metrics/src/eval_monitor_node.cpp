#include <ros/ros.h>
#include <rosgraph_msgs/Log.h>
#include <nav_msgs/Odometry.h>
#include <sensor_msgs/PointCloud2.h>
#include <geometry_msgs/PoseStamped.h>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>

#include <Eigen/Eigen>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <queue>
#include <sstream>
#include <string>
#include <vector>

class EvalMonitorNode {
public:
  EvalMonitorNode(ros::NodeHandle& nh, ros::NodeHandle& pnh) : nh_(nh), pnh_(pnh) {
    pnh_.param("drone_num", drone_num_, 4);
    pnh_.param("r_comm", r_comm_, 5.0);
    pnh_.param("map_model", map_model_, std::string("open_plan_office"));
    pnh_.param("method_name", method_name_, std::string("C2-Explorer"));
    pnh_.param("experiment_group", experiment_group_, std::string("baseline_repro"));
    pnh_.param("seed", seed_, 0);
    pnh_.param("max_duration_s", max_duration_s_, 240.0);
    pnh_.param("pre_trigger_wait_s", pre_trigger_wait_s_, 6.0);
    pnh_.param("output_json", output_json_, std::string("/tmp/eval_result.json"));
    pnh_.param("output_csv", output_csv_, std::string(""));

    // Load map bounding box (either from private nh or global nh)
    auto getParamFallback = [&](const std::string& key, double def_val) {
      double v = def_val;
      if (!pnh_.getParam(key, v)) {
        nh_.param(key, v, def_val);
      }
      return v;
    };

    box_min_.x() = getParamFallback("sdf_map/box_min_x", -15.0);
    box_min_.y() = getParamFallback("sdf_map/box_min_y", -15.0);
    box_min_.z() = getParamFallback("sdf_map/box_min_z", 0.5);
    box_max_.x() = getParamFallback("sdf_map/box_max_x", 15.0);
    box_max_.y() = getParamFallback("sdf_map/box_max_y", 15.0);
    box_max_.z() = getParamFallback("sdf_map/box_max_z", 2.0);
    resolution_ = getParamFallback("sdf_map/resolution", 0.10);
    max_ray_length_ = getParamFallback("sdf_map/max_ray_length", 10.0);

    inv_res_ = 1.0 / resolution_;
    nx_ = std::max(1, static_cast<int>(std::ceil((box_max_.x() - box_min_.x()) * inv_res_)));
    ny_ = std::max(1, static_cast<int>(std::ceil((box_max_.y() - box_min_.y()) * inv_res_)));
    nz_ = std::max(1, static_cast<int>(std::ceil((box_max_.z() - box_min_.z()) * inv_res_)));
    total_box_voxels_ = nx_ * ny_ * nz_;

    gt_occ_.assign(total_box_voxels_, 0);
    gt_reachable_.assign(total_box_voxels_, 1);
    global_explored_.assign(total_box_voxels_, 0);
    flight_seen_mask_.assign(total_box_voxels_, 0);
    total_reachable_voxels_ = total_box_voxels_;

    have_odom_.assign(drone_num_ + 1, false);
    have_cloud_.assign(drone_num_ + 1, false);
    drone_ready_trigger_.assign(drone_num_ + 1, false);
    drone_in_idle_.assign(drone_num_ + 1, false);
    drone_finished_.assign(drone_num_ + 1, false);
    odom_pos_.assign(drone_num_ + 1, Eigen::Vector3d::Zero());
    spawn_pos_.assign(drone_num_ + 1, Eigen::Vector3d::Zero());
    prev_odom_pos_.assign(drone_num_ + 1, Eigen::Vector3d::Zero());
    odom_vel_.assign(drone_num_ + 1, Eigen::Vector3d::Zero());
    prev_odom_time_.assign(drone_num_ + 1, 0.0);
    path_length_.assign(drone_num_ + 1, 0.0);
    path_length_at_idle_.assign(drone_num_ + 1, 0.0);
    active_flight_dist_.assign(drone_num_ + 1, 0.0);
    active_flight_time_.assign(drone_num_ + 1, 0.0);
    active_dist_at_idle_.assign(drone_num_ + 1, 0.0);
    active_time_at_idle_.assign(drone_num_ + 1, 0.0);
    last_sync_time_.assign(drone_num_ + 1, 0.0);
    drone_last_idle_time_.assign(drone_num_ + 1, ros::Time(0));

    trigger_pub_ = nh_.advertise<geometry_msgs::PoseStamped>("/move_base_simple/goal", 10);
    global_cloud_sub_ =
        nh_.subscribe("/map_generator/global_cloud", 2, &EvalMonitorNode::onGlobalCloud, this);
    rosout_sub_ = nh_.subscribe("/rosout", 2000, &EvalMonitorNode::onRosout, this);

    for (int k = 1; k <= drone_num_; ++k) {
      std::string odom_topic = "/lidar_slam/odom_" + std::to_string(k);
      std::string cloud_topic = "/quad_" + std::to_string(k) + "/pcl_render_node/cloud";
      odom_subs_.push_back(nh_.subscribe<nav_msgs::Odometry>(
          odom_topic, 50, boost::bind(&EvalMonitorNode::onOdom, this, _1, k)));
      cloud_subs_.push_back(nh_.subscribe<sensor_msgs::PointCloud2>(
          cloud_topic, 10, boost::bind(&EvalMonitorNode::onCloud, this, _1, k)));
    }

    node_init_time_ = ros::Time::now();
    ctrl_timer_ = nh_.createTimer(ros::Duration(0.1), &EvalMonitorNode::onCtrlTimer, this);
    aoi_timer_ = nh_.createTimer(ros::Duration(0.5), &EvalMonitorNode::onAoiTimer, this);
    cov_timer_ = nh_.createTimer(ros::Duration(1.0), &EvalMonitorNode::onCovTimer, this);

    ROS_INFO("[EvalMonitor] Initialized for map=%s drones=%d r_comm=%.2f box=[%.1f..%.1f, %.1f..%.1f, %.1f..%.1f] voxels=%d",
        map_model_.c_str(), drone_num_, r_comm_, box_min_.x(), box_max_.x(), box_min_.y(),
        box_max_.y(), box_min_.z(), box_max_.z(), total_box_voxels_);
  }

private:
  inline bool inBox(const Eigen::Vector3d& p) const {
    return p.x() >= box_min_.x() && p.x() < box_max_.x() &&
           p.y() >= box_min_.y() && p.y() < box_max_.y() &&
           p.z() >= box_min_.z() && p.z() < box_max_.z();
  }

  inline int toIndex(int ix, int iy, int iz) const {
    return (ix * ny_ + iy) * nz_ + iz;
  }

  inline int posToIndex(const Eigen::Vector3d& p) const {
    int ix = static_cast<int>(std::floor((p.x() - box_min_.x()) * inv_res_));
    int iy = static_cast<int>(std::floor((p.y() - box_min_.y()) * inv_res_));
    int iz = static_cast<int>(std::floor((p.z() - box_min_.z()) * inv_res_));
    ix = std::max(0, std::min(nx_ - 1, ix));
    iy = std::max(0, std::min(ny_ - 1, iy));
    iz = std::max(0, std::min(nz_ - 1, iz));
    return toIndex(ix, iy, iz);
  }

  void onGlobalCloud(const sensor_msgs::PointCloud2ConstPtr& msg) {
    if (gt_cloud_received_) return;
    pcl::PointCloud<pcl::PointXYZ> cloud;
    pcl::fromROSMsg(*msg, cloud);
    if (cloud.empty()) return;

    int occ_cnt = 0;
    for (const auto& pt : cloud.points) {
      if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
      Eigen::Vector3d p(pt.x, pt.y, pt.z);
      if (inBox(p)) {
        int idx = posToIndex(p);
        if (!gt_occ_[idx]) {
          gt_occ_[idx] = 1;
          ++occ_cnt;
        }
      }
    }
    gt_cloud_received_ = true;
    ROS_INFO("[EvalMonitor] Ground-truth cloud received (%zu pts, %d occupied voxels in box).",
        cloud.size(), occ_cnt);
  }

  void computeReachableMask() {
    if (reachable_computed_) return;
    reachable_computed_ = true;
    if (!gt_cloud_received_) return;

    std::vector<uint8_t> visited_free(total_box_voxels_, 0);
    std::queue<int> q;

    for (int k = 1; k <= drone_num_; ++k) {
      if (!have_odom_[k]) continue;
      Eigen::Vector3d p = odom_pos_[k];
      p.x() = std::max(box_min_.x() + 0.05, std::min(box_max_.x() - 0.05, p.x()));
      p.y() = std::max(box_min_.y() + 0.05, std::min(box_max_.y() - 0.05, p.y()));
      p.z() = std::max(box_min_.z() + 0.05, std::min(box_max_.z() - 0.05, p.z()));
      int base_ix = static_cast<int>(std::floor((p.x() - box_min_.x()) * inv_res_));
      int base_iy = static_cast<int>(std::floor((p.y() - box_min_.y()) * inv_res_));
      int base_iz = static_cast<int>(std::floor((p.z() - box_min_.z()) * inv_res_));
      for (int dx = -3; dx <= 3; ++dx) {
        for (int dy = -3; dy <= 3; ++dy) {
          for (int dz = -3; dz <= 3; ++dz) {
            int ix = base_ix + dx, iy = base_iy + dy, iz = base_iz + dz;
            if (ix < 0 || ix >= nx_ || iy < 0 || iy >= ny_ || iz < 0 || iz >= nz_) continue;
            int idx = toIndex(ix, iy, iz);
            if (!gt_occ_[idx] && !visited_free[idx]) {
              visited_free[idx] = 1;
              q.push(idx);
            }
          }
        }
      }
    }

    const int dirs[6][3] = { { 1, 0, 0 }, { -1, 0, 0 }, { 0, 1, 0 }, { 0, -1, 0 }, { 0, 0, 1 },
      { 0, 0, -1 } };
    std::fill(gt_reachable_.begin(), gt_reachable_.end(), 0);

    while (!q.empty()) {
      int cur = q.front();
      q.pop();
      gt_reachable_[cur] = 1;
      int tmp = cur;
      int iz = tmp % nz_;
      tmp /= nz_;
      int iy = tmp % ny_;
      int ix = tmp / ny_;
      for (int d = 0; d < 6; ++d) {
        int nx = ix + dirs[d][0];
        int ny = iy + dirs[d][1];
        int nz = iz + dirs[d][2];
        if (nx < 0 || nx >= nx_ || ny < 0 || ny >= ny_ || nz < 0 || nz >= nz_) continue;
        int nidx = toIndex(nx, ny, nz);
        if (gt_occ_[nidx]) {
          // Visible surface obstacle voxel
          gt_reachable_[nidx] = 1;
        } else if (!visited_free[nidx]) {
          visited_free[nidx] = 1;
          q.push(nidx);
        }
      }
    }

    int cnt = 0;
    for (uint8_t r : gt_reachable_) {
      if (r) ++cnt;
    }
    if (cnt > total_box_voxels_ / 10) {
      total_reachable_voxels_ = cnt;
    } else {
      // Fallback if spawn points were outside a wall
      std::fill(gt_reachable_.begin(), gt_reachable_.end(), 1);
      total_reachable_voxels_ = total_box_voxels_;
    }
    ROS_INFO("[EvalMonitor] Reachable ground-truth voxels in box: %d / %d (%.1f%%)",
        total_reachable_voxels_, total_box_voxels_,
        100.0 * total_reachable_voxels_ / std::max(1, total_box_voxels_));
  }

  void onOdom(const nav_msgs::OdometryConstPtr& msg, int drone_id) {
    Eigen::Vector3d pos(
        msg->pose.pose.position.x, msg->pose.pose.position.y, msg->pose.pose.position.z);
    Eigen::Vector3d vel(
        msg->twist.twist.linear.x, msg->twist.twist.linear.y, msg->twist.twist.linear.z);
    double t = msg->header.stamp.toSec() > 1.0 ? msg->header.stamp.toSec() : ros::Time::now().toSec();

    if (!have_odom_[drone_id]) {
      have_odom_[drone_id] = true;
      odom_pos_[drone_id] = pos;
      spawn_pos_[drone_id] = pos;
      prev_odom_pos_[drone_id] = pos;
      odom_vel_[drone_id] = vel;
      prev_odom_time_[drone_id] = t;
      return;
    }

    if (expl_started_ && !all_finished_) {
      double ds = (pos - prev_odom_pos_[drone_id]).norm();
      double dt = t - prev_odom_time_[drone_id];
      if (!drone_finished_[drone_id] && ds > 1e-4 && ds < 2.0) {
        path_length_[drone_id] += ds;
        double spd = vel.norm();
        if (spd < 1e-3 && dt > 1e-4) spd = ds / dt;
        if (!drone_in_idle_[drone_id] && spd > 0.05 && dt > 0.0 && dt < 0.5) {
          active_flight_dist_[drone_id] += ds;
          active_flight_time_[drone_id] += dt;
        }
      }
      if (!drone_in_idle_[drone_id] && !drone_finished_[drone_id]) {
        path_length_at_idle_[drone_id] = path_length_[drone_id];
        active_dist_at_idle_[drone_id] = active_flight_dist_[drone_id];
        active_time_at_idle_[drone_id] = active_flight_time_[drone_id];
      }
    } else if (triggered_ && !expl_started_) {
      if ((pos - spawn_pos_[drone_id]).norm() > 0.12) {
        startExplorationClock(ros::Time::now());
      }
    }

    odom_pos_[drone_id] = pos;
    prev_odom_pos_[drone_id] = pos;
    odom_vel_[drone_id] = vel;
    prev_odom_time_[drone_id] = t;
  }

  void onCloud(const sensor_msgs::PointCloud2ConstPtr& msg, int drone_id) {
    if (!have_odom_[drone_id] || all_finished_) return;
    have_cloud_[drone_id] = true;
    pcl::PointCloud<pcl::PointXYZ> cloud;
    pcl::fromROSMsg(*msg, cloud);
    if (cloud.empty()) return;

    const Eigen::Vector3d cam = odom_pos_[drone_id];
    const size_t stride = (cloud.points.size() > 8000) ? 2 : 1;
    const uint8_t dbit = static_cast<uint8_t>(1u << ((drone_id - 1) & 7));
    const bool record_flight =
        expl_started_ && !drone_in_idle_[drone_id] && !drone_finished_[drone_id];

    for (size_t i = 0; i < cloud.points.size(); i += stride) {
      const auto& pt = cloud.points[i];
      if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
      Eigen::Vector3d end_p(pt.x, pt.y, pt.z);
      Eigen::Vector3d diff = end_p - cam;
      double dist = diff.norm();
      if (dist < 0.15) continue;
      double use_len = std::min(dist, max_ray_length_);
      Eigen::Vector3d dir = diff / dist;

      for (double s = 0.10; s <= use_len; s += 0.08) {
        Eigen::Vector3d p = cam + s * dir;
        if (inBox(p)) {
          int idx = posToIndex(p);
          global_explored_[idx] = 1;
          if (record_flight) {
            flight_seen_mask_[idx] |= dbit;
          }
        }
      }
      if (dist <= max_ray_length_ && inBox(end_p)) {
        int idx = posToIndex(end_p);
        global_explored_[idx] = 1;
        if (record_flight) {
          flight_seen_mask_[idx] |= dbit;
        }
      }
    }
  }

  void startExplorationClock(const ros::Time& t) {
    if (expl_started_) return;
    expl_started_ = true;
    expl_start_time_ = t;
    for (int k = 1; k <= drone_num_; ++k) {
      last_sync_time_[k] = t.toSec();
      path_length_[k] = 0.0;
      path_length_at_idle_[k] = 0.0;
      active_flight_dist_[k] = 0.0;
      active_flight_time_[k] = 0.0;
      active_dist_at_idle_[k] = 0.0;
      active_time_at_idle_[k] = 0.0;
    }
    // Sample t = 0 coverage immediately
    cov_samples_.emplace_back(0.0, computeCoveragePct());
    ROS_INFO("[EvalMonitor] Exploration clock started at t=%.3f (initial coverage=%.2f%%)",
        t.toSec(), cov_samples_.back().second);
  }

  void onRosout(const rosgraph_msgs::LogConstPtr& msg) {
    if (all_finished_) return;
    const std::string& s = msg->msg;
    size_t dpos = s.find("Drone ");
    size_t fpos = s.find(" from ");
    size_t tpos = s.find(" to ");
    if (dpos == std::string::npos || fpos == std::string::npos || tpos == std::string::npos ||
        !(dpos < fpos && fpos < tpos)) {
      return;
    }

    int id = 0;
    try {
      id = std::stoi(s.substr(dpos + 6, fpos - (dpos + 6)));
    } catch (...) {
      return;
    }
    if (id < 1 || id > drone_num_) return;

    std::string to_state = s.substr(tpos + 4);
    while (!to_state.empty() &&
           (to_state.back() == ' ' || to_state.back() == '\n' || to_state.back() == '\r')) {
      to_state.pop_back();
    }

    ros::Time stamp = msg->header.stamp.isZero() ? ros::Time::now() : msg->header.stamp;

    if (to_state == "WAIT_TRIGGER") {
      drone_ready_trigger_[id] = true;
    } else if (to_state == "PUB_TRAJ" || to_state == "EXEC_TRAJ") {
      if (triggered_ && !expl_started_) {
        startExplorationClock(stamp);
      }
      drone_in_idle_[id] = false;
      drone_finished_[id] = false;
    } else if (to_state == "PLAN_TRAJ") {
      drone_in_idle_[id] = false;
      drone_finished_[id] = false;
    } else if (to_state == "IDLE") {
      drone_in_idle_[id] = true;
      drone_last_idle_time_[id] = stamp;
      path_length_at_idle_[id] = path_length_[id];
      active_dist_at_idle_[id] = active_flight_dist_[id];
      active_time_at_idle_[id] = active_flight_time_[id];
    } else if (to_state == "FINISH") {
      drone_in_idle_[id] = true;
      drone_finished_[id] = true;
      if (drone_last_idle_time_[id].isZero()) {
        drone_last_idle_time_[id] = stamp;
        path_length_at_idle_[id] = path_length_[id];
        active_dist_at_idle_[id] = active_flight_dist_[id];
        active_time_at_idle_[id] = active_flight_time_[id];
      }
    }
  }

  void refreshPairwiseSync(double now_sec) {
    for (int a = 1; a <= drone_num_; ++a) {
      if (!have_odom_[a]) continue;
      for (int b = a + 1; b <= drone_num_; ++b) {
        if (!have_odom_[b]) continue;
        if ((odom_pos_[a] - odom_pos_[b]).norm() <= r_comm_) {
          last_sync_time_[a] = now_sec;
          last_sync_time_[b] = now_sec;
        }
      }
    }
  }

  double computeCoveragePct() const {
    if (total_reachable_voxels_ <= 0) return 0.0;
    int explored = 0;
    for (int i = 0; i < total_box_voxels_; ++i) {
      if (gt_reachable_[i] && global_explored_[i]) {
        ++explored;
      }
    }
    double pct = 100.0 * static_cast<double>(explored) / static_cast<double>(total_reachable_voxels_);
    return std::min(100.0, std::max(0.0, pct));
  }

  double computeRedundantRatioPct() const {
    int seen_any = 0;
    int seen_multi = 0;
    for (int i = 0; i < total_box_voxels_; ++i) {
      if (!gt_reachable_[i]) continue;
      uint8_t m = flight_seen_mask_[i];
      if (m == 0) continue;
      ++seen_any;
      // Check if >= 2 bits are set
      if ((m & (m - 1)) != 0) {
        ++seen_multi;
      }
    }
    if (seen_any <= 0) return 0.0;
    return 100.0 * static_cast<double>(seen_multi) / static_cast<double>(seen_any);
  }

  void publishTrigger() {
    geometry_msgs::PoseStamped goal;
    goal.header.stamp = ros::Time::now();
    goal.header.frame_id = "world";
    goal.pose.position.x = 0.0;
    goal.pose.position.y = 0.0;
    goal.pose.position.z = 1.0;
    goal.pose.orientation.w = 1.0;
    trigger_pub_.publish(goal);
  }

  void onCtrlTimer(const ros::TimerEvent&) {
    if (all_finished_) return;
    ros::Time now = ros::Time::now();

    if (!triggered_) {
      bool all_odom = true;
      bool all_wait = true;
      bool all_cloud = true;
      for (int k = 1; k <= drone_num_; ++k) {
        if (!have_odom_[k]) all_odom = false;
        if (!drone_ready_trigger_[k]) all_wait = false;
        if (!have_cloud_[k]) all_cloud = false;
      }
      if (!all_odom) return;
      if ((all_wait && all_cloud) || (now - node_init_time_).toSec() > 25.0) {
        if (ready_since_.isZero()) {
          ready_since_ = now;
        }
        if ((now - ready_since_).toSec() >= pre_trigger_wait_s_ &&
            (gt_cloud_received_ || (now - node_init_time_).toSec() > 26.0)) {
          computeReachableMask();
          publishTrigger();
          triggered_ = true;
          trigger_time_ = now;
          last_trigger_pub_ = now;
          ROS_INFO("[EvalMonitor] Sent /move_base_simple/goal trigger!");
        }
      }
      return;
    }

    if (!expl_started_) {
      if ((now - last_trigger_pub_).toSec() >= 0.6) {
        publishTrigger();
        last_trigger_pub_ = now;
      }
      if ((now - trigger_time_).toSec() > 4.0) {
        startExplorationClock(trigger_time_);
      }
      return;
    }

    refreshPairwiseSync(now.toSec());

    bool all_done = true;
    for (int k = 1; k <= drone_num_; ++k) {
      if (!drone_finished_[k]) {
        all_done = false;
        break;
      }
    }

    double elapsed = (now - expl_start_time_).toSec();
    bool timed_out = (elapsed >= max_duration_s_);

    if (all_done || timed_out) {
      finalizeAndExit(all_done, timed_out, now);
    }
  }

  void onAoiTimer(const ros::TimerEvent&) {
    if (!expl_started_ || all_finished_) return;
    double now_sec = ros::Time::now().toSec();
    refreshPairwiseSync(now_sec);
    double t_rel = now_sec - expl_start_time_.toSec();

    double sum_k = 0.0;
    for (int k = 1; k <= drone_num_; ++k) {
      double aoi = (drone_num_ <= 1 || r_comm_ >= 9000.0)
                       ? 0.0
                       : std::max(0.0, now_sec - last_sync_time_[k]);
      sum_k += aoi;
    }
    aoi_samples_.emplace_back(t_rel, sum_k / std::max(1, drone_num_));
  }

  void onCovTimer(const ros::TimerEvent&) {
    if (!expl_started_ || all_finished_) return;
    double t_rel = (ros::Time::now() - expl_start_time_).toSec();
    cov_samples_.emplace_back(t_rel, computeCoveragePct());
  }

  void finalizeAndExit(bool all_done, bool timed_out, const ros::Time& now) {
    if (all_finished_) return;
    all_finished_ = true;

    ros::Time end_time = now;
    if (all_done) {
      ros::Time max_idle(0);
      for (int k = 1; k <= drone_num_; ++k) {
        if (drone_last_idle_time_[k] > max_idle) {
          max_idle = drone_last_idle_time_[k];
        }
      }
      if (!max_idle.isZero() && max_idle > expl_start_time_) {
        end_time = max_idle;
      }
    }

    double expl_time_s = std::max(0.1, (end_time - expl_start_time_).toSec());

    double total_path_m = 0.0;
    double total_active_dist = 0.0;
    double total_active_time = 0.0;
    for (int k = 1; k <= drone_num_; ++k) {
      double pk = (all_done && path_length_at_idle_[k] > 0.0) ? path_length_at_idle_[k]
                                                              : path_length_[k];
      total_path_m += pk;
      double ad = (all_done && active_dist_at_idle_[k] > 0.0) ? active_dist_at_idle_[k]
                                                              : active_flight_dist_[k];
      double at = (all_done && active_time_at_idle_[k] > 0.0) ? active_time_at_idle_[k]
                                                              : active_flight_time_[k];
      total_active_dist += ad;
      total_active_time += at;
    }

    double avg_vel_mps = (total_active_time > 0.1)
                             ? (total_active_dist / total_active_time)
                             : (total_path_m / std::max(0.1, expl_time_s * drone_num_));

    double redundant_pct = (drone_num_ <= 1) ? 0.0 : computeRedundantRatioPct();

    double aoi_sum = 0.0;
    int aoi_cnt = 0;
    for (const auto& s : aoi_samples_) {
      if (s.first <= expl_time_s + 0.25) {
        aoi_sum += s.second;
        ++aoi_cnt;
      }
    }
    double mean_aoi_s = (r_comm_ >= 9000.0 || drone_num_ <= 1)
                            ? 0.0
                            : ((aoi_cnt > 0) ? (aoi_sum / aoi_cnt) : 0.0);

    std::vector<std::pair<double, double>> filtered_cov;
    for (const auto& c : cov_samples_) {
      if (c.first <= expl_time_s + 0.05) {
        filtered_cov.push_back(c);
      }
    }
    double final_cov = computeCoveragePct();
    filtered_cov.emplace_back(expl_time_s, final_cov);

    // Build coverage JSON array string
    std::ostringstream cov_ss;
    cov_ss << std::fixed << std::setprecision(2) << "[";
    for (size_t i = 0; i < filtered_cov.size(); ++i) {
      if (i > 0) cov_ss << ",";
      cov_ss << "[" << filtered_cov[i].first << "," << filtered_cov[i].second << "]";
    }
    cov_ss << "]";

    // Write output JSON
    {
      std::ofstream jf(output_json_);
      jf << std::fixed << std::setprecision(4);
      jf << "{\n"
         << "  \"experiment_group\": \"" << experiment_group_ << "\",\n"
         << "  \"method\": \"" << method_name_ << "\",\n"
         << "  \"map_model\": \"" << map_model_ << "\",\n"
         << "  \"drone_num\": " << drone_num_ << ",\n"
         << "  \"r_comm\": " << r_comm_ << ",\n"
         << "  \"seed\": " << seed_ << ",\n"
         << "  \"completed\": " << (all_done ? "true" : "false") << ",\n"
         << "  \"timed_out\": " << (timed_out ? "true" : "false") << ",\n"
         << "  \"final_coverage_pct\": " << final_cov << ",\n"
         << "  \"exploration_time_s\": " << expl_time_s << ",\n"
         << "  \"total_path_length_m\": " << total_path_m << ",\n"
         << "  \"avg_velocity_mps\": " << avg_vel_mps << ",\n"
         << "  \"redundant_exploration_ratio_pct\": " << redundant_pct << ",\n"
         << "  \"mean_aoi_s\": " << mean_aoi_s << ",\n"
         << "  \"coverage_timeseries\": " << cov_ss.str() << "\n"
         << "}\n";
    }

    if (!output_csv_.empty()) {
      bool write_header = false;
      {
        std::ifstream chk(output_csv_);
        write_header = !chk.good() || chk.peek() == std::ifstream::traits_type::eof();
      }
      std::ofstream cf(output_csv_, std::ios::app);
      if (write_header) {
        cf << "experiment_group,method,scene,drone_num,r_comm,seed,completed,"
              "exploration_time_s,total_path_length_m,avg_velocity_mps,"
              "redundant_exploration_ratio_pct,mean_aoi_s,coverage_timeseries\n";
      }
      cf << std::fixed << std::setprecision(4)
         << experiment_group_ << "," << method_name_ << "," << map_model_ << ","
         << drone_num_ << "," << r_comm_ << "," << seed_ << "," << (all_done ? 1 : 0) << ","
         << expl_time_s << "," << total_path_m << "," << avg_vel_mps << ","
         << redundant_pct << "," << mean_aoi_s << ",\"" << cov_ss.str() << "\"\n";
    }

    ROS_WARN("[EVAL_MONITOR_DONE] method=%s map=%s N=%d r_comm=%.1f seed=%d completed=%d "
             "time=%.2fs path=%.2fm vel=%.2fm/s redund=%.2f%% aoi=%.2fs cov=%.1f%%",
        method_name_.c_str(), map_model_.c_str(), drone_num_, r_comm_, seed_, all_done ? 1 : 0,
        expl_time_s, total_path_m, avg_vel_mps, redundant_pct, mean_aoi_s, final_cov);

    ros::Duration(0.3).sleep();
    ros::shutdown();
  }

  ros::NodeHandle nh_, pnh_;
  int drone_num_ = 4;
  double r_comm_ = 5.0;
  std::string map_model_, method_name_, experiment_group_, output_json_, output_csv_;
  int seed_ = 0;
  double max_duration_s_ = 240.0;
  double pre_trigger_wait_s_ = 3.0;

  Eigen::Vector3d box_min_, box_max_;
  double resolution_ = 0.10, inv_res_ = 10.0, max_ray_length_ = 10.0;
  int nx_ = 1, ny_ = 1, nz_ = 1, total_box_voxels_ = 1, total_reachable_voxels_ = 1;

  std::vector<uint8_t> gt_occ_, gt_reachable_, global_explored_, flight_seen_mask_;
  bool gt_cloud_received_ = false;
  bool reachable_computed_ = false;
  bool triggered_ = false;
  bool expl_started_ = false;
  bool all_finished_ = false;

  ros::Time node_init_time_, ready_since_, trigger_time_, last_trigger_pub_, expl_start_time_;

  std::vector<bool> have_odom_, have_cloud_, drone_ready_trigger_, drone_in_idle_, drone_finished_;
  std::vector<Eigen::Vector3d> odom_pos_, spawn_pos_, prev_odom_pos_, odom_vel_;
  std::vector<double> prev_odom_time_, path_length_, path_length_at_idle_;
  std::vector<double> active_flight_dist_, active_flight_time_, active_dist_at_idle_,
      active_time_at_idle_;
  std::vector<double> last_sync_time_;
  std::vector<ros::Time> drone_last_idle_time_;

  std::vector<std::pair<double, double>> aoi_samples_;
  std::vector<std::pair<double, double>> cov_samples_;

  ros::Publisher trigger_pub_;
  ros::Subscriber global_cloud_sub_, rosout_sub_;
  std::vector<ros::Subscriber> odom_subs_, cloud_subs_;
  ros::Timer ctrl_timer_, aoi_timer_, cov_timer_;
};

int main(int argc, char** argv) {
  ros::init(argc, argv, "eval_monitor_node");
  ros::NodeHandle nh;
  ros::NodeHandle pnh("~");
  EvalMonitorNode monitor(nh, pnh);
  ros::MultiThreadedSpinner spinner(2);
  spinner.spin();
  return 0;
}
