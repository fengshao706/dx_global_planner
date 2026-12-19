//
// Created by root on 2026/9/13.
//

#include "dx_global_planner/dx_global_planner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <utility>

#include <sys/stat.h>
#include <sys/types.h>
#include <boost/thread/lock_types.hpp>
#include <pluginlib/class_list_macros.h>
#include <ros/package.h>
#include <ros/ros.h>

#include <mbf_msgs/GetPathResult.h>
#include <nav_msgs/Path.h>
#include <tf/transform_datatypes.h>
#include <visualization_msgs/Marker.h>
#include "dx_global_planner/sfc_gen.hpp"
#include "dx_global_planner/optimizer.hpp"
#include <rm_msgs/SetMincoLimits.h>

namespace
{
  struct PlanTimer
{
  using Clock = std::chrono::steady_clock;

  Clock::time_point t0;
  Clock::time_point tA0, tA1;
  Clock::time_point tB0, tB1;
  Clock::time_point tD0, tD1;
  Clock::time_point tE0, tE1;
  Clock::time_point tC0, tC1;

  std::ofstream* out;
  std::string name;
  size_t waypoints = 0;
  size_t plan_pts = 0;

  explicit PlanTimer(std::ofstream* o, std::string n)
    : out(o), name(std::move(n))
  {
    const auto now = Clock::now();
    t0 = tA0 = tA1 = tB0 = tB1 = tC0 = tC1 = tD0 = tD1 = tE0 = tE1 = now;
  }

  ~PlanTimer()
  {
    if (!out || !out->is_open())
      return;
    const auto now = Clock::now();
    if (tA1 < tA0) tA1 = now;
    if (tB1 < tB0) tB1 = now;
    if (tD1 < tD0) tD1 = now;
    if (tE1 < tE0) tE1 = now;
    if (tC1 < tC0) tC1 = now;
    const auto us = [](Clock::time_point a, Clock::time_point b) {
      return std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
    };

    *out << std::left << std::setw(20) << name << ' '
         << std::right
         << std::setw(10) << us(tA0, tA1) << ' '
         << std::setw(12) << us(tB0, tB1) << ' '
         << std::setw(10) << us(tD0, tD1) << ' '
         << std::setw(12) << us(tE0, tE1) << ' '
         << std::setw(10) << us(tC0, tC1) << ' '
         << std::setw(11) << us(t0, now) << ' '
         << std::setw(10) << waypoints << ' '
         << std::setw(9) << plan_pts << '\n';
    out->flush();
  }
};

/**@brief 将由多条直线围成的多边形转换为角点表示
 *@param hp 直线方程集合
 *@param verts 输出的角点集合
 * **/
inline bool polygonOfHalfPlanes(const Eigen::MatrixX3d& hp, std::vector<Eigen::Vector2d>& verts)
{
  verts.clear();
  const int rows = static_cast<int>(hp.rows());
  if (rows < 3 || hp.cols() != 3)
    return false;

  std::vector<Eigen::Vector2d> cand;
  cand.reserve(static_cast<size_t>(rows) * static_cast<size_t>(rows));
  for (int i = 0; i < rows; ++i)
  {
    for (int j = i + 1; j < rows; ++j)
    {
      const double det = hp(i, 0) * hp(j, 1) - hp(j, 0) * hp(i, 1);
      if (std::abs(det) < 1e-12)
        continue;

      Eigen::Vector2d x;
      x(0) = (hp(i, 1) * hp(j, 2) - hp(j, 1) * hp(i, 2)) / det;
      x(1) = (hp(i, 2) * hp(j, 0) - hp(j, 2) * hp(i, 0)) / det;

      bool inside = true;
      for (int k = 0; k < rows && inside; ++k)
        inside = (hp(k, 0) * x(0) + hp(k, 1) * x(1) + hp(k, 2)) <= 1e-9;
      if (inside)
        cand.push_back(x);
    }
  }
  if (cand.size() < 3)
    return false;

  Eigen::Vector2d mean = Eigen::Vector2d::Zero();
  for (const Eigen::Vector2d& p : cand)
    mean += p;
  mean /= static_cast<double>(cand.size());

  std::sort(cand.begin(), cand.end(),
            [&mean](const Eigen::Vector2d& l, const Eigen::Vector2d& r) {
              return std::atan2(l.y() - mean.y(), l.x() - mean.x()) <
                     std::atan2(r.y() - mean.y(), r.x() - mean.x());
            });

  verts.push_back(cand.front());
  for (size_t k = 1; k < cand.size(); ++k)
  {
    if ((cand[k] - verts.back()).norm() > 1e-6)
      verts.push_back(cand[k]);
  }
  if (verts.size() >= 2 && (verts.front() - verts.back()).norm() <= 1e-6)
    verts.pop_back();
  return verts.size() >= 3;
}

/**@brief 在轨迹上找距 p 最近的时刻，返回该时刻的位置/速度/加速度与最近距离
 *@param traj 轨迹多项式
 *@param p 查询点
 *@param coarse_dt 粗搜索步长
 *@param refine_ratio 精搜索步长相对于粗搜索的步长的比例
 *@param pva 输出的结果，行为x,y，列为位置速度加速度
 *@param dist 查询出来的点和待查询点之间的距离
* **/
inline bool projectOnTrajectory(const Trajectory<5>& traj, const Eigen::Vector2d& p,
                                double coarse_dt, double refine_ratio,
                                Eigen::Matrix<double, 2, 3>& pva, double& dist)
{
  const double total = traj.getTotalDuration();
  if (!(total > coarse_dt))
    return false;

  double best_t = 0.0;
  double best_d2 = std::numeric_limits<double>::max();
  const int samples = std::max(10, static_cast<int>(total / coarse_dt) + 1);
  for (int i = 0; i < samples; ++i)
  {
    const double t = total * i / (samples - 1);
    const double d2 = (traj.getPos(t) - p).squaredNorm();
    if (d2 < best_d2)
    {
      best_d2 = d2;
      best_t = t;
    }
  }

  const double range = coarse_dt * 2.0;
  const double step = coarse_dt * refine_ratio;
  for (double t = std::max(0.0, best_t - range);
       t <= std::min(total, best_t + range); t += step)
  {
    const double d2 = (traj.getPos(t) - p).squaredNorm();
    if (d2 < best_d2)
    {
      best_d2 = d2;
      best_t = t;
    }
  }

  pva.col(0) = traj.getPos(best_t);
  pva.col(1) = traj.getVel(best_t);
  pva.col(2) = traj.getAcc(best_t);
  dist = std::sqrt(best_d2);
  return true;
}

constexpr double kMincoVelLimitMax = 10.0;
constexpr double kMincoAccLimitMax = 20.0;

double sanitizeLimit(double v, double upper, double fallback)
{
  if (!std::isfinite(v) || v <= 0.0 || v > upper)
    return fallback;
  return v;
}
}  // namespace

namespace dx_global_planner
{

DxGlobalPlanner::DxGlobalPlanner()
  : name_(""), initialized_(false), cancel_requested_(false)
{
}

DxGlobalPlanner::~DxGlobalPlanner()
{
}

void DxGlobalPlanner::initialize(std::string name, costmap_2d::Costmap2DROS* costmap_ros)
{
  (void)costmap_ros;
  name_ = std::move(name);
  pnh_ = ros::NodeHandle("~/" + name_);

  if (!initializeImpl())
  {
    initialized_ = false;
    ROS_WARN("[%s] plugin init failed", name_.c_str());
  }
}

bool DxGlobalPlanner::initializeImpl()
{
  if (initialized_)
    return true;

  cost_weight_ = load_param("cost_weight", 1.0);
  occ_threshold_ = load_param("occ_threshold", 0.5);
  mask_num_layers_ = load_param("mask_num_layers", 1);
  simplify_threshold_ = load_param("simplify_threshold", 0.1);
  enable_sfc_test_ = load_param("enable_sfc_test", true);
  sfc_progress_ = load_param("sfc_progress", 0.8);
  sfc_range_ = load_param("sfc_range", 1.5);
  sfc_point_stride_ = load_param("sfc_point_stride", 3);
  trajectory_samples_ = load_param("trajectory_samples", 40);
  snap_start_enabled_ = load_param("snap_start_enabled", true);
  snap_start_search_radius_ = load_param("snap_start_search_radius", 0.5);
  snap_goal_enabled_ = load_param("snap_goal_enabled", true);
  snap_goal_search_radius_ = load_param("snap_goal_search_radius", 1.0);
  minco_time_weight_ = sanitizeLimit(load_param("minco_time_weight", 10.0), 1.0e6, 10.0);
  yaml_minco_time_weight_ = minco_time_weight_;
  minco_pos_weight_ = load_param("minco_pos_weight", 100.0);
  minco_vel_weight_ = load_param("minco_vel_weight", 10.0);
  minco_acc_weight_ = load_param("minco_acc_weight", 10.0);
  minco_esdf_weight_ = load_param("minco_esdf_weight", 100.0);
  minco_safe_distance_ = load_param("minco_safe_distance", 0.3);
  minco_smooth_eps_ = load_param("minco_smooth_eps", 1.0e-2);
  minco_integral_res_ = load_param("minco_integral_res", 16);
  minco_length_per_piece_ = load_param("minco_length_per_piece", 1.0);
  minco_max_iter_ = load_param("minco_max_iter", 500);
  minco_rel_cost_tol_ = load_param("minco_rel_cost_tol", 1.0e-3);
  minco_max_vel_ = load_param("minco_max_vel", 5.0);
  minco_max_acc_ = load_param("minco_max_acc", 2.0);
  minco_max_vel_ = sanitizeLimit(minco_max_vel_, kMincoVelLimitMax, 5.0);
  minco_max_acc_ = sanitizeLimit(minco_max_acc_, kMincoAccLimitMax, 2.0);
  minco_continuity_threshold_ = load_param("minco_continuity_threshold", 0.3);
  minco_traj_validity_ = load_param("minco_traj_validity", 2.0);
  minco_proj_resolution_ = load_param("minco_proj_resolution", 0.02);
  esdf_topic_ = load_param<std::string>("esdf_topic", "/dx_map_server/esdf");
  obstacle_distance_threshold_ =
    static_cast<float>(std::max(0.0, load_param("obstacle_distance_threshold", 0.0)));

  astar_.setOccThs(occ_threshold_);
  astar_.setCostWeight(cost_weight_);

  plan_pub_ = pnh_.advertise<nav_msgs::Path>("plan", 1);
  sfc_test_pub_ = pnh_.advertise<visualization_msgs::MarkerArray>("sfc_test", 1);
  traj_smooth_pub_ = pnh_.advertise<nav_msgs::Path>("traj_smooth", 1);
  traj_poly_pub_ = pnh_.advertise<DxPolynomialTrajectory>("traj_poly", 1);

  set_minco_time_weight_server_ = pnh_.advertiseService(
    "set_minco_limits", &DxGlobalPlanner::setMincoTimeWeightCallback, this);

  {
    const std::string pkg = ros::package::getPath("dx_global_planner");
    if (!pkg.empty())
    {
      const std::string dir = pkg + "/debug";
      ::mkdir(dir.c_str(), 0755);  // ensure exists

      char stamp[32];
      std::time_t nowt = std::time(nullptr);
      std::tm tmv;
      localtime_r(&nowt, &tmv);
      std::strftime(stamp, sizeof stamp, "%Y%m%d_%H%M%S", &tmv);

      log_stream_.open((dir + "/" + stamp + ".log").c_str(), std::ios::out | std::ios::app);
      if (log_stream_.is_open())
      {
        char line[64];
        std::strftime(line, sizeof line, "%Y-%m-%d %H:%M:%S", std::localtime(&nowt));
        log_stream_ << "# boot " << line << '\n'
                    << std::left << std::setw(20) << "name" << ' '
                    << std::right
                    << std::setw(10) << "astar_us" << ' '
                    << std::setw(12) << "simplify_us" << ' '
                    << std::setw(10) << "firi_us" << ' '
                    << std::setw(12) << "msetup_us" << ' '
                    << std::setw(10) << "solve_us" << ' '
                    << std::setw(11) << "total_us" << ' '
                    << std::setw(10) << "waypoints" << ' '
                    << std::setw(9) << "plan_pts" << '\n';
        log_stream_.flush();
      }
    }
  }

  esdf_sub_ = pnh_.subscribe(esdf_topic_, 1, &DxGlobalPlanner::esdfCallback, this);
  ROS_INFO("[%s] subscribing ESDF map: %s", name_.c_str(), esdf_topic_.c_str());

  initialized_ = true;
  return true;
}

void DxGlobalPlanner::esdfCallback(const dx_map_server::EsdfMap::ConstPtr& msg)
{
  if (!msg || msg->width == 0 || msg->height == 0 ||
      msg->distance.size() != static_cast<size_t>(msg->width) * msg->height)
  {
    ROS_WARN_THROTTLE(1.0, "[%s] ignore malformed ESDF message", name_.c_str());
    return;
  }

  boost::shared_ptr<EsdfSnapshot> snap(new EsdfSnapshot);
  snap->frame_id = msg->header.frame_id;
  snap->resolution = msg->resolution;
  snap->origin_x = msg->origin_x;
  snap->origin_y = msg->origin_y;
  snap->width = msg->width;
  snap->height = msg->height;
  snap->distance = msg->distance;

  std::lock_guard<std::mutex> lock(esdf_mutex_);
  esdf_latest_ = snap;
}

DxGlobalPlanner::EsdfSnapshotPtr DxGlobalPlanner::snapshotEsdf() const
{
  std::lock_guard<std::mutex> lock(esdf_mutex_);
  return esdf_latest_;
}

bool DxGlobalPlanner::setMincoTimeWeightCallback(rm_msgs::SetMincoLimits::Request& req,
                                                 rm_msgs::SetMincoLimits::Response& res)
{
  const bool valid = req.use_yaml ||
                     (std::isfinite(req.time_weight) && req.time_weight > 0.0 && req.time_weight <= 1.0e6);
  double time_weight = 0.0;
  {
    std::lock_guard<std::mutex> lock(time_weight_mutex_);
    time_weight = (req.use_yaml || !valid) ? yaml_minco_time_weight_ : req.time_weight;
    minco_time_weight_ = time_weight;
  }

  res.success = valid;
  if (req.use_yaml)
  {
    ROS_INFO("[%s] MINCO time weight reset to yaml: %.3f", name_.c_str(), time_weight);
  }
  else if (valid)
  {
    ROS_INFO("[%s] MINCO time weight via service: %.3f", name_.c_str(), time_weight);
  }
  else
  {
    ROS_WARN("[%s] invalid MINCO time weight, reverted to yaml: %.3f",
             name_.c_str(), time_weight);
  }
  return true;
}

  /**@brief mbf规划线程入口
   *@param start 规划起始点
   *@param goal 规划终点
   *@param tolerance mbf的终点容差
   *@param plan 输出的采样位姿点
   *@param cost 代价
   *@param message 人类可读结果消息
   * **/
uint32_t DxGlobalPlanner::makePlan(const geometry_msgs::PoseStamped& start,
                                   const geometry_msgs::PoseStamped& goal,
                                   double tolerance,
                                   std::vector<geometry_msgs::PoseStamped>& plan,
                                   double& cost,
                                   std::string& message)
{
  (void)tolerance;  //未使用终点容差
  plan.clear();
  cost = 0.0;
  message.clear();
  cancel_requested_.store(false);

  PlanTimer pt(&log_stream_, name_);

  if (!initialized_ && !initializeImpl())
  {
    message = name_ + ": plugin not uninitialized";
    return mbf_msgs::GetPathResult::NOT_INITIALIZED;
  }

  const double max_vel_limit = minco_max_vel_;
  const double max_acc_limit = minco_max_acc_;
  double time_weight = 0.0;
  {
    std::lock_guard<std::mutex> lock(time_weight_mutex_);
    time_weight = minco_time_weight_;
  }

  //必须先收到ESDF消息，否则不规划
  const EsdfSnapshotPtr snap = snapshotEsdf();
  if (!snap)
  {
    message = name_ + ": no ESDF received on " + esdf_topic_;
    ROS_WARN_THROTTLE(1.0, "[%s] %s", name_.c_str(), message.c_str());
    return mbf_msgs::GetPathResult::MAP_ERROR;
  }

  const std::string& frame = snap->frame_id;
  if (start.header.frame_id != frame)
  {
    message = name_ + ": start frame=" + start.header.frame_id + " and map frame=" + frame + " not consistent";
    return mbf_msgs::GetPathResult::INVALID_START;
  }
  if (goal.header.frame_id != frame)
  {
    message = name_ + ": goal frame=" + goal.header.frame_id + " and map frame=" + frame + " not consistent";
    return mbf_msgs::GetPathResult::INVALID_GOAL;
  }

  if (!refreshMap(*snap))
  {
    message = name_ + ": ESDF map invalid";
    return mbf_msgs::GetPathResult::MAP_ERROR;
  }

  int scx = 0, scy = 0, gcx = 0, gcy = 0;
  ROS_INFO_THROTTLE(1.0, "[%s] start=(%.2f,%.2f) goal=(%.2f,%.2f)",
                    name_.c_str(), start.pose.position.x, start.pose.position.y,
                    goal.pose.position.x, goal.pose.position.y);
  if (!cellOf(start.pose.position.x, start.pose.position.y, scx, scy) ||
      !cellOf(goal.pose.position.x, goal.pose.position.y, gcx, gcy))
  {
    message = name_ + ": start/goal out of map";
    ROS_WARN_STREAM(message);
    return mbf_msgs::GetPathResult::OUT_OF_MAP;
  }

  float sx = static_cast<float>(start.pose.position.x);
  float sy = static_cast<float>(start.pose.position.y);
  float gx = static_cast<float>(goal.pose.position.x);
  float gy = static_cast<float>(goal.pose.position.y);

  geometry_msgs::PoseStamped plan_start = start;
  geometry_msgs::PoseStamped goal_used = goal;

  if (astar_.pointInObsticle(sx, sy)) //起点在障碍物里面就尝试寻找最近的非障碍物栅格作为起点
  {
    float nx = 0.f, ny = 0.f;
    if (snap_start_enabled_ &&
        findNearestFreeCell(sx, sy, static_cast<float>(snap_start_search_radius_), nx, ny))
    {
      ROS_WARN_THROTTLE(1.0, "[%s] start (%.2f,%.2f) in obstacle, snapped to (%.2f,%.2f)",
                        name_.c_str(), sx, sy, nx, ny);
      sx = nx;
      sy = ny;
      plan_start.pose.position.x = nx;
      plan_start.pose.position.y = ny;
      cellOf(sx, sy, scx, scy);
    }
    else
    {
      message = name_ + ": start point is in obsticle";
      ROS_WARN_STREAM(message);
      return mbf_msgs::GetPathResult::BLOCKED_START;
    }
  }
  if (astar_.pointInObsticle(gx, gy)) //终点被占（如敌方机器人）时吸附到最近自由格，而不是直接放弃
  {
    float nx = 0.f, ny = 0.f;
    if (snap_goal_enabled_ &&
        findNearestFreeCell(gx, gy, static_cast<float>(snap_goal_search_radius_), nx, ny))
    {
      ROS_WARN_THROTTLE(1.0, "[%s] goal (%.2f,%.2f) in obstacle, snapped to (%.2f,%.2f)",
                        name_.c_str(), gx, gy, nx, ny);
      gx = nx;
      gy = ny;
      goal_used.pose.position.x = nx;
      goal_used.pose.position.y = ny;
      cellOf(gx, gy, gcx, gcy);
    }
    else
    {
      message = name_ + ": goal point is in obsticle";
      ROS_WARN_STREAM(message);
      return mbf_msgs::GetPathResult::BLOCKED_GOAL;
    }
  }

  pt.tA0 = std::chrono::steady_clock::now();  // A*阶段开始（含势场初始化）
  astar_.initCostMap();  //由ESDF距离生成代价地图

  auto costMap = astar_.getCostMap();

  if (cancel_requested_.load())
  {
    message = name_ + ": cancel goal";
    return mbf_msgs::GetPathResult::CANCELED;
  }

  //起终点同一栅格的情况
  if (scx == gcx && scy == gcy)
  {
    plan.push_back(plan_start);
    plan.push_back(goal_used);
    publishPlan(plan);
    message = "OK";
    return mbf_msgs::GetPathResult::SUCCESS;
  }

  auto raw = astar_.search(Eigen::Vector2f(sx, sy), Eigen::Vector2f(gx, gy));
  pt.tA1 = std::chrono::steady_clock::now();  //A*阶段结束

  if (cancel_requested_.load())
  {
    message = name_ + ": cancel goal";
    return mbf_msgs::GetPathResult::CANCELED;
  }

  if (raw.size() < 2) //没有足够的A*点的情况
  {
    message = name_ + ": no valid path";
    ROS_WARN_STREAM(message);
    return mbf_msgs::GetPathResult::NO_PATH_FOUND;
  }

  pt.tB0 = std::chrono::steady_clock::now();  //路径化简开始
  auto simplified = astar_.simplifyPath(raw, static_cast<float>(simplify_threshold_));
  auto waypoints = astar_.simplifyPathHypot(simplified);
  pt.tB1 = std::chrono::steady_clock::now();  //路径化简结束
  if (waypoints.size() < 2)
  {
    message = name_ + ": simplified path is empty";
    ROS_WARN_STREAM(message);
    return mbf_msgs::GetPathResult::NO_PATH_FOUND;
  }

  cost = astar_.getLength(waypoints);

  std::vector<Eigen::MatrixX3d> hlines;
  if (!sfc_pc_.empty() && waypoints.size() >= 2 &&
      sfc_progress_ > 0.0 && sfc_range_ > 0.0)
  {
    std::vector<Eigen::Vector2d> sfc_path(waypoints.size());
    for (size_t i = 0; i < waypoints.size(); ++i)
      sfc_path[i] = Eigen::Vector2d(waypoints[i].x(), waypoints[i].y());

    pt.tD0 = std::chrono::steady_clock::now();
    sfc_gen::convexCover(sfc_path, sfc_pc_, sfc_low_, sfc_high_,
                         sfc_progress_, sfc_range_, hlines);
    sfc_gen::shortCut(hlines);
    pt.tD1 = std::chrono::steady_clock::now();

    const long sfc_us =
      std::chrono::duration_cast<std::chrono::microseconds>(pt.tD1 - pt.tD0).count();

    if (enable_sfc_test_)
      publishSfcTest(hlines);
  }

  std::vector<Eigen::Vector2f> sampled;

      if (hlines.size() < 2)
      {
        message = name_ + ": corridor unavailable";
        ROS_WARN("[%s] minco: corridor unavailable (hlines=%zu)", name_.c_str(), hlines.size());
        return mbf_msgs::GetPathResult::NO_PATH_FOUND;
      }

      Eigen::Matrix<double, 2, 3> headPVA;
      headPVA.col(0) = Eigen::Vector2d(plan_start.pose.position.x, plan_start.pose.position.y);
      headPVA.col(1).setZero();
      headPVA.col(2).setZero();

      const Eigen::Vector2d goal_xy(goal_used.pose.position.x, goal_used.pose.position.y);
      bool warm_started = false;
      if (has_last_traj_ &&
          (ros::Time::now() - last_traj_stamp_).toSec() < minco_traj_validity_ &&
          (last_goal_ - goal_xy).norm() < 0.1)
      {
        Eigen::Matrix<double, 2, 3> proj;
        double proj_dist = 0.0;
        if (projectOnTrajectory(last_traj_, headPVA.col(0), minco_proj_resolution_,
                                0.1, proj, proj_dist) &&
            proj_dist < minco_continuity_threshold_)
        {
          headPVA.col(1) = proj.col(1);
          headPVA.col(2) = proj.col(2);

          const double vel_norm = headPVA.col(1).norm();
          if (max_vel_limit > 0.0 && vel_norm > max_vel_limit)
            headPVA.col(1) *= (max_vel_limit / vel_norm);
          const double acc_norm = headPVA.col(2).norm();
          if (max_acc_limit > 0.0 && acc_norm > max_acc_limit)
            headPVA.col(2) *= (max_acc_limit / acc_norm);

          warm_started = true;
        }
      }

      Eigen::Matrix<double, 2, 3> tailPVA;
      tailPVA.col(0) = Eigen::Vector2d(goal_used.pose.position.x, goal_used.pose.position.y);
      tailPVA.col(1).setZero();
      tailPVA.col(2).setZero();

      Eigen::VectorXd magnitudeBounds(2);
      magnitudeBounds << max_vel_limit, max_acc_limit;
      Eigen::VectorXd penaltyWeights(4);
      penaltyWeights << minco_pos_weight_, minco_vel_weight_,
                        minco_acc_weight_, minco_esdf_weight_;

      pt.tE0 = std::chrono::steady_clock::now();
      const bool setup_ok = minco_opt_.setup(
        time_weight, headPVA, tailPVA, hlines,
        minco_length_per_piece_, minco_smooth_eps_, minco_integral_res_,
        magnitudeBounds, penaltyWeights, minco_max_iter_,
        esdf_field_, minco_safe_distance_);
      pt.tE1 = std::chrono::steady_clock::now();

      Trajectory<5> minco_traj;
      pt.tC0 = std::chrono::steady_clock::now();
      if (setup_ok)
        minco_opt_.optimize(minco_traj, minco_rel_cost_tol_);
      pt.tC1 = std::chrono::steady_clock::now();

      if (cancel_requested_.load())
      {
        message = name_ + ": Cancel plan";
        return mbf_msgs::GetPathResult::CANCELED;
      }

      const int minco_pieces = minco_traj.getPieceNum();
      if (!setup_ok || minco_pieces <= 0)
      {
        message = name_ + ": minco setup/optimize failed";
        ROS_WARN("[%s] minco: setup=%d pieces=%d",
                 name_.c_str(), static_cast<int>(setup_ok), minco_pieces);
        return mbf_msgs::GetPathResult::NO_PATH_FOUND;
      }

      Eigen::MatrixXd xs(minco_pieces, 6);
      Eigen::MatrixXd ys(minco_pieces, 6);
      std::vector<double> seg_times(static_cast<size_t>(minco_pieces));
      for (int k = 0; k < minco_pieces; ++k)
      {
        const Piece<5>& pc = minco_traj[k];
        const Piece<5>::CoefficientMat& cm = pc.getCoeffMat();
        xs.row(k) = cm.row(0);
        ys.row(k) = cm.row(1);
        seg_times[static_cast<size_t>(k)] = pc.getDuration();
      }

      if (!buildTrajectoryPlan(xs, ys, seg_times, trajectory_samples_,
                               plan_start, goal_used, frame, plan, sampled))
      {
        message = name_ + ": minco sampling failed";
        ROS_WARN("[%s] minco: sampling failed", name_.c_str());
        return mbf_msgs::GetPathResult::NO_PATH_FOUND;
      }

      cost = astar_.getLength(sampled);

      std::vector<geometry_msgs::PoseStamped> smooth_poses;
      std::vector<Eigen::Vector2f> smooth_pts;
      if (buildTrajectoryPlan(xs, ys, seg_times, 11,
                              plan_start, goal_used, frame, smooth_poses, smooth_pts))
      {
        publishSmoothTraj(smooth_poses, start.header);
      }

      publishPolynomialTraj(xs, ys, seg_times, plan_start, frame);

      last_traj_ = minco_traj;
      last_traj_stamp_ = ros::Time::now();
      last_goal_ = goal_xy;
      has_last_traj_ = true;

  pt.waypoints = waypoints.size();
  pt.plan_pts = plan.size();

  publishPlan(plan);

  message = "OK";
  return mbf_msgs::GetPathResult::SUCCESS;
}

void DxGlobalPlanner::publishPlan(const std::vector<geometry_msgs::PoseStamped>& plan)
{
  if (!plan_pub_ || plan.empty())
    return;
  nav_msgs::Path path_msg;
  path_msg.header = plan.front().header;
  path_msg.poses = plan;
  plan_pub_.publish(path_msg);
}

void DxGlobalPlanner::publishSfcTest(const std::vector<Eigen::MatrixX3d>& hlines)
{
  if (!sfc_test_pub_ || hlines.empty())
    return;

  visualization_msgs::MarkerArray markers;
  markers.markers.reserve(hlines.size());

  std::vector<Eigen::Vector2d> verts;
  int nextId = 0;
  for (size_t i = 0; i < hlines.size(); ++i)
  {
    if (!polygonOfHalfPlanes(hlines[i], verts))
      continue;

    visualization_msgs::Marker m;
    m.header.frame_id = map_frame_;
    m.header.stamp = ros::Time::now();
    m.ns = "sfc_test";
    m.id = nextId++;
    m.type = visualization_msgs::Marker::LINE_STRIP;
    m.action = visualization_msgs::Marker::ADD;
    m.pose.orientation.w = 1.0;
    m.scale.x = 0.03;
    m.color.r = 0.25f; m.color.g = 0.25f; m.color.b = 1.0f; m.color.a = 0.9f;
    m.lifetime = ros::Duration();

    m.points.reserve(verts.size() + 1);
    for (const Eigen::Vector2d& p : verts)
    {
      geometry_msgs::Point gp;
      gp.x = p.x();
      gp.y = p.y();
      gp.z = 0.0;
      m.points.push_back(gp);
    }
    m.points.push_back(m.points.front());
    markers.markers.push_back(std::move(m));
  }

  for (int id = nextId; id < sfc_test_marker_count_; ++id)
  {
    visualization_msgs::Marker del;
    del.header.frame_id = map_frame_;
    del.header.stamp = ros::Time::now();
    del.ns = "sfc_test";
    del.id = id;
    del.action = visualization_msgs::Marker::DELETE;
    markers.markers.push_back(std::move(del));
  }
  sfc_test_marker_count_ = nextId;

  if (!markers.markers.empty())
    sfc_test_pub_.publish(markers);
}

void DxGlobalPlanner::publishSmoothTraj(const std::vector<geometry_msgs::PoseStamped>& poses,
                                        const std_msgs::Header& header)
{
  if (!traj_smooth_pub_ || poses.empty())
    return;
  nav_msgs::Path msg;
  msg.header = header;
  msg.poses = poses;
  traj_smooth_pub_.publish(msg);
}

void DxGlobalPlanner::publishPolynomialTraj(const Eigen::MatrixXd& xs,
                                            const Eigen::MatrixXd& ys,
                                            const std::vector<double>& segTimes,
                                            const geometry_msgs::PoseStamped& start,
                                            const std::string& frame)
{
  if (!traj_poly_pub_)
    return;

  if (xs.rows() <= 0 || xs.rows() != ys.rows() || xs.cols() != ys.cols() ||
      static_cast<size_t>(xs.rows()) != segTimes.size())
    return;

  const int segments = static_cast<int>(xs.rows());
  const int order = static_cast<int>(xs.cols());

  DxPolynomialTrajectory msg;
  msg.header.frame_id = frame;
  msg.header.stamp = ros::Time::now();
  msg.trajectory_id = ++traj_id_;
  msg.start_time = start.header.stamp;
  msg.durations = segTimes;
  msg.coefficients.reserve(static_cast<size_t>(segments) * 2 * order);

  for (int k = 0; k < segments; ++k)
  {
    for (int j = 0; j < order; ++j)
      msg.coefficients.push_back(xs(k, j));
    for (int j = 0; j < order; ++j)
      msg.coefficients.push_back(ys(k, j));
  }

  traj_poly_pub_.publish(msg);
}

bool DxGlobalPlanner::buildTrajectoryPlan(const Eigen::MatrixXd& xs, const Eigen::MatrixXd& ys,
                                          const std::vector<double>& segTimes, int div,
                                          const geometry_msgs::PoseStamped& start,
                                          const geometry_msgs::PoseStamped& goal,
                                          const std::string& frame,
                                          std::vector<geometry_msgs::PoseStamped>& plan,
                                          std::vector<Eigen::Vector2f>& sampled)
{
  //校验
  if (div < 1 || segTimes.empty() || xs.cols() == 0 || xs.rows() != ys.rows() ||
      xs.cols() != ys.cols() || segTimes.size() != static_cast<size_t>(xs.rows()))
    return false;

  std::vector<Eigen::Vector2f> pts;
  std::vector<double> times;
  pts.reserve(static_cast<size_t>(xs.rows()) * (div + 1));
  times.reserve(pts.size());

  double total = 0.0;
  for (int k = 0; k < xs.rows(); ++k)
  {
    const double T = segTimes[static_cast<size_t>(k)];
    for (int i = 0; i <= div; ++i)
    {
      if (i > 0) total += T / div;
      if (k + 1 < xs.rows() && i == div)
        continue;

      const double t = (i / static_cast<double>(div)) * T;
      double px = 0.0, py = 0.0;
      for (int j = 0; j < xs.cols(); ++j)
      {
        px = px * t + xs(k, j);
        py = py * t + ys(k, j);
      }
      pts.emplace_back(static_cast<float>(px), static_cast<float>(py));
      times.push_back(total);
    }
  }

  if (pts.size() < 2)
    return false;

  sampled = pts;
  fillPoses(pts, times, start, goal, frame, plan, true);
  return true;
}

void DxGlobalPlanner::fillPoses(const std::vector<Eigen::Vector2f>& pts, const std::vector<double>& times,
                                const geometry_msgs::PoseStamped& start, const geometry_msgs::PoseStamped& goal,
                                const std::string& frame, std::vector<geometry_msgs::PoseStamped>& plan,
                                bool snapLastToGoal)
{
  plan.clear();
  plan.reserve(pts.size());
  for (size_t i = 0; i < pts.size(); ++i)
  {
    geometry_msgs::PoseStamped pose;
    pose.header = start.header;
    pose.header.frame_id = frame;
    pose.pose.position.x = pts[i].x();
    pose.pose.position.y = pts[i].y();
    pose.pose.position.z = 0.0;

    if (i + 1 < pts.size())
    {
      const float dx = pts[i + 1].x() - pts[i].x();
      const float dy = pts[i + 1].y() - pts[i].y();
      pose.pose.orientation = yawToQuat(std::atan2(dy, dx));
    }
    else
    {
      pose.pose.orientation = goal.pose.orientation;
      if (snapLastToGoal)
      {
        pose.pose.position.x = goal.pose.position.x;
        pose.pose.position.y = goal.pose.position.y;
      }
    }

    if (!times.empty())
      pose.header.stamp = start.header.stamp + ros::Duration(times[i]);

    plan.push_back(std::move(pose));
  }
}

bool DxGlobalPlanner::cancel()
{
  cancel_requested_.store(true);
  has_last_traj_ = false;
  return true;
}

bool DxGlobalPlanner::refreshMap(const EsdfSnapshot& snap)
{
  const unsigned int w = snap.width;
  const unsigned int h = snap.height;
  if (w == 0 || h == 0 || !(snap.resolution > 0.f))
    return false;
  if (snap.distance.size() != static_cast<size_t>(w) * h)
    return false;

  const double res = snap.resolution;
  const double ox = snap.origin_x;
  const double oy = snap.origin_y;

  astar_.setMapping(static_cast<float>(res));
  astar_.setOriginPos(static_cast<float>(ox), static_cast<float>(oy));

  if (occupancy_mask_.size() != static_cast<size_t>(w) * h)
    occupancy_mask_.resize(static_cast<size_t>(w) * h);

  const float thr = (obstacle_distance_threshold_ > 0.f)
                      ? obstacle_distance_threshold_
                      : static_cast<float>(0.5 * res);
  for (size_t i = 0; i < occupancy_mask_.size(); ++i)
    occupancy_mask_[i] = (snap.distance[i] < thr) ? static_cast<unsigned char>(0)
                                                  : static_cast<unsigned char>(255);

  sfc_low_ = Eigen::Vector2d(ox, oy);
  sfc_high_ = Eigen::Vector2d(ox + static_cast<double>(w) * res,
                              oy + static_cast<double>(h) * res);
  sfc_pc_.clear();
    const unsigned int pstride = static_cast<unsigned int>(std::max(1, sfc_point_stride_));
    for (unsigned int by = 0; by < h; by += pstride)
    {
      const unsigned int yEnd = std::min(h, by + pstride);
      for (unsigned int bx = 0; bx < w; bx += pstride)
      {
        const unsigned int xEnd = std::min(w, bx + pstride);
        bool picked = false;
        for (unsigned int y = by; y < yEnd && !picked; ++y)
        {
          for (unsigned int x = bx; x < xEnd; ++x)
          {
            const size_t idx = static_cast<size_t>(y) * w + x;
            if (occupancy_mask_[idx] != 0)
              continue;
            if (!(x == 0 || y == 0 || x + 1 >= w || y + 1 >= h ||
                  occupancy_mask_[idx - 1] != 0 || occupancy_mask_[idx + 1] != 0 ||
                  occupancy_mask_[idx - w] != 0 || occupancy_mask_[idx + w] != 0))
              continue;
            sfc_pc_.emplace_back((static_cast<double>(x) + 0.5) * res + ox,
                                 (static_cast<double>(y) + 0.5) * res + oy);
            picked = true;
            break;
          }
        }
      }
    }

  astar_.setMap(static_cast<int>(w), static_cast<int>(h), occupancy_mask_.data());
  astar_.setMaskNumLayers(mask_num_layers_);
  astar_.setDistanceField(snap.distance, static_cast<int>(w), static_cast<int>(h), thr);

  map_w_ = w;
  map_h_ = h;
  map_origin_x_ = ox;
  map_origin_y_ = oy;
  map_resolution_ = res;
  map_frame_ = snap.frame_id;

  esdf_field_ = std::make_shared<optimizer::EsdfField>(
    snap.resolution, snap.origin_x, snap.origin_y,
    static_cast<int>(w), static_cast<int>(h), snap.distance);
  return true;
}

bool DxGlobalPlanner::cellOf(double x, double y, int& cx, int& cy) const
{
  const double gx = (x - map_origin_x_) / map_resolution_;
  const double gy = (y - map_origin_y_) / map_resolution_;
  cx = static_cast<int>(std::floor(gx));
  cy = static_cast<int>(std::floor(gy));
  return cx >= 0 && cx < static_cast<int>(map_w_) && cy >= 0 && cy < static_cast<int>(map_h_);
}

bool DxGlobalPlanner::findNearestFreeCell(float x, float y, float radius, float& nx, float& ny)
{
  if (radius <= 0.f || map_resolution_ <= 0.0)
    return false;

  int cx = 0, cy = 0;
  if (!cellOf(x, y, cx, cy))
    return false;

  const int r = static_cast<int>(std::ceil(radius / map_resolution_));
  float best_d2 = -1.f;
  for (int dx = -r; dx <= r; ++dx)
  {
    for (int dy = -r; dy <= r; ++dy)
    {
      const int ix = cx + dx;
      const int iy = cy + dy;
      if (ix < 0 || iy < 0 ||
          ix >= static_cast<int>(map_w_) || iy >= static_cast<int>(map_h_))
        continue;

      const float wx = static_cast<float>(map_origin_x_ + (ix + 0.5) * map_resolution_);
      const float wy = static_cast<float>(map_origin_y_ + (iy + 0.5) * map_resolution_);
      if (astar_.pointInObsticle(wx, wy))
        continue;

      const float d2 = (wx - x) * (wx - x) + (wy - y) * (wy - y);
      if (best_d2 < 0.f || d2 < best_d2)
      {
        best_d2 = d2;
        nx = wx;
        ny = wy;
      }
    }
  }
  return best_d2 >= 0.f;
}

geometry_msgs::Quaternion DxGlobalPlanner::yawToQuat(double yaw)
{
  return tf::createQuaternionMsgFromYaw(yaw);
}

}  // namespace dx_global_planner

PLUGINLIB_EXPORT_CLASS(dx_global_planner::DxGlobalPlanner, mbf_costmap_core::CostmapPlanner)