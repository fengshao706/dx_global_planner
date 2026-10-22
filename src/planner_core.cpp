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

namespace
{
// 规划耗时计时：makePlan 任意 return 路径都会在析构里写一行日志（µs）。
// 未运行的阶段保持 t0 初值，差值为 0。
struct PlanTimer
{
  using Clock = std::chrono::steady_clock;

  Clock::time_point t0;   // makePlan 开始
  Clock::time_point tA0, tA1;  // A*（initCostMap+search）
  Clock::time_point tB0, tB1;  // 路径化简（simplify+simplifyPathHypot）
  Clock::time_point tD0, tD1;  // 走廊生成（sfc_gen::convexCover 内的 firi + shortCut）
  Clock::time_point tE0, tE1;  // MINCO setup（多面体顶点枚举 + 最短路初值的内层 L-BFGS）
  Clock::time_point tC0, tC1;  // 轨迹求解（MINCO optimize 或 ms_.solve）

  std::ofstream* out;
  std::string name;
  size_t waypoints = 0;
  size_t plan_pts = 0;
  int backend = 0;   // 0=折线回退, 1=MinimumSnap, 2=MINCO

  static const char* backendName(int b)
  {
    return (b == 2) ? "minco" : (b == 1) ? "snap" : "polyline";
  }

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
    // 阶段只拍到起点、未拍到终点（提前 return）时，把终点补成返回时刻，
    // 避免 tX1 仍是初值 t0 造成负耗时；未启动的阶段两值相等(0)。
    if (tA1 < tA0) tA1 = now;
    if (tB1 < tB0) tB1 = now;
    if (tD1 < tD0) tD1 = now;
    if (tE1 < tE0) tE1 = now;
    if (tC1 < tC0) tC1 = now;
    const auto us = [](Clock::time_point a, Clock::time_point b) {
      return std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
    };
    // 列顺序 = 时间顺序；固定列宽 + 右对齐数字，保证逐列对齐
    *out << std::left << std::setw(20) << name << ' '
         << std::right
         << std::setw(10) << us(tA0, tA1) << ' '
         << std::setw(12) << us(tB0, tB1) << ' '
         << std::setw(10) << us(tD0, tD1) << ' '
         << std::setw(12) << us(tE0, tE1) << ' '
         << std::setw(10) << us(tC0, tC1) << ' '
         << std::setw(11) << us(t0, now) << ' '
         << std::setw(10) << waypoints << ' '
         << std::setw(9) << plan_pts << ' '
         << std::setw(10) << backendName(backend) << '\n';
    out->flush();
  }
};

// 半平面集合 {x : hp.row·[x,y,1] <= 0} → 多边形顶点（凸，按极角排序）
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

// 在轨迹上找距 p 最近的时刻，返回该时刻的位置/速度/加速度与最近距离。
// 用于 MINCO 的投影热启动：新轨迹继承上一条轨迹在机器人处的速度与加速度，
// 避免每次重规划都把机器人当成从静止重新起步（否则重规划频率高时会掐死参考时钟）。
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
  (void)costmap_ros;  // 本插件不再读 costmap，地图改由 ESDF 话题提供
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
  corridor_max_range_ = load_param("corridor_max_range", 5.0);
  corridor_shrink_ = load_param("corridor_shrink", 0.0);
  enable_sfc_test_ = load_param("enable_sfc_test", true);
  sfc_progress_ = load_param("sfc_progress", 0.8);
  sfc_range_ = load_param("sfc_range", 1.5);
  sfc_point_stride_ = load_param("sfc_point_stride", 3);
  snap_order_ = load_param("snap_order", 6);
  snap_max_dx_ = load_param("snap_max_dx", 3);
  snap_max_speed_ = load_param("snap_max_speed", 5.0);
  snap_acc_ = load_param("snap_acc", 2.0);
  snap_time_limit_ = load_param("snap_time_limit", 0.5);
  snap_iter_ = load_param("snap_iter", 6);
  ms_backend_ = load_param("ms_backend", 1);
  snap_norm_time_ = load_param("snap_norm_time", true);
  trajectory_samples_ = load_param("trajectory_samples", 40);
  snap_start_enabled_ = load_param("snap_start_enabled", true);
  snap_start_search_radius_ = load_param("snap_start_search_radius", 0.5);
  snap_goal_enabled_ = load_param("snap_goal_enabled", true);
  snap_goal_search_radius_ = load_param("snap_goal_search_radius", 1.0);
  traj_backend_ = load_param("traj_backend", 0);
  minco_time_weight_ = load_param("minco_time_weight", 10.0);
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
  minco_max_vel_ = load_param("minco_max_vel", snap_max_speed_);
  minco_max_acc_ = load_param("minco_max_acc", snap_acc_);
  minco_continuity_threshold_ = load_param("minco_continuity_threshold", 0.3);
  minco_traj_validity_ = load_param("minco_traj_validity", 2.0);
  minco_proj_resolution_ = load_param("minco_proj_resolution", 0.02);
  esdf_topic_ = load_param<std::string>("esdf_topic", "/dx_map_server/esdf");
  obstacle_distance_threshold_ =
    static_cast<float>(std::max(0.0, load_param("obstacle_distance_threshold", 0.0)));

  astar_.setOccThs(occ_threshold_);
  astar_.setCostWeight(cost_weight_);

  ms_.setOrder(snap_order_);
  ms_.setMaxDx(snap_max_dx_);
  ms_.setTL(snap_time_limit_);

  // 全局路径 topic，rviz 直接查看：~/<name>/plan（如 /move_base_flex/DxGlobalPlanner/plan）
  plan_pub_ = pnh_.advertise<nav_msgs::Path>("plan", 1);
  // 方形走廊 topic，rviz 查看：~/<name>/corridors
  corridor_pub_ = pnh_.advertise<visualization_msgs::MarkerArray>("corridors", 1);
  // sfc_gen 测试走廊 topic，rviz 查看：~/<name>/sfc_test
  sfc_test_pub_ = pnh_.advertise<visualization_msgs::MarkerArray>("sfc_test", 1);
  // 平滑轨迹 topic，MPC/观察：~/<name>/traj_smooth
  traj_smooth_pub_ = pnh_.advertise<nav_msgs::Path>("traj_smooth", 1);
  // 多项式系数 topic，MPC 直接求值：~/<name>/traj_poly
  traj_poly_pub_ = pnh_.advertise<DxPolynomialTrajectory>("traj_poly", 1);

  // 规划耗时日志：debug/<YYYYMMDD_HHMMSS>.log，每次规划追加一行（µs）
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
                    << std::setw(9) << "plan_pts" << ' '
                    << std::setw(10) << "backend" << '\n';
        log_stream_.flush();
      }
    }
  }

  // ESDF 地图订阅：~/<name>/esdf_topic，默认 /dx_map_server/esdf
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

uint32_t DxGlobalPlanner::makePlan(const geometry_msgs::PoseStamped& start,
                                   const geometry_msgs::PoseStamped& goal,
                                   double tolerance,
                                   std::vector<geometry_msgs::PoseStamped>& plan,
                                   double& cost,
                                   std::string& message)
{
  (void)tolerance;  // v1 未使用终点容差
  plan.clear();
  cost = 0.0;
  message.clear();
  cancel_requested_.store(false);

  // 规划耗时日志（析构时写一行，覆盖所有 return 路径）
  PlanTimer pt(&log_stream_, name_);

  if (!initialized_ && !initializeImpl())
  {
    message = name_ + ": plugin not uninitialized";
    return mbf_msgs::GetPathResult::NOT_INITIALIZED;
  }

  // 保护：必须先收到 ESDF 消息，否则不规划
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
  // 终点吸附后（如敌方占据目标）统一改用此副本，保证下游 fillPoses / tailPVA
  // 用的都是吸附后的坐标 —— 否则末端会被 snapLastToGoal 钉回障碍里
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

  pt.tA0 = std::chrono::steady_clock::now();  // A* 阶段开始（含势场初始化）
  astar_.initCostMap();  // 由 ESDF 距离生成代价地图

  auto costMap = astar_.getCostMap();

  if (cancel_requested_.load())
  {
    message = name_ + ": cancel goal";
    return mbf_msgs::GetPathResult::CANCELED;
  }

  // 起终点同一栅格：无需搜索，直接输出两端姿态
  if (scx == gcx && scy == gcy)
  {
    plan.push_back(plan_start);
    plan.push_back(goal_used);
    publishPlan(plan);
    message = "OK";
    return mbf_msgs::GetPathResult::SUCCESS;
  }

  auto raw = astar_.search(Eigen::Vector2f(sx, sy), Eigen::Vector2f(gx, gy));
  pt.tA1 = std::chrono::steady_clock::now();  // A* 阶段结束

  if (cancel_requested_.load())
  {
    message = name_ + ": cancel goal";
    return mbf_msgs::GetPathResult::CANCELED;
  }

  // search 的失败哨兵：只返回 {start} 一个点
  if (raw.size() < 2)
  {
    message = name_ + ": no valid path";
    ROS_WARN_STREAM(message);
    return mbf_msgs::GetPathResult::NO_PATH_FOUND;
  }

  pt.tB0 = std::chrono::steady_clock::now();  // 路径化简开始
  auto simplified = astar_.simplifyPath(raw, static_cast<float>(simplify_threshold_));
  auto waypoints = astar_.simplifyPathHypot(simplified);
  pt.tB1 = std::chrono::steady_clock::now();  // 路径化简结束
  if (waypoints.size() < 2)
  {
    message = name_ + ": simplified path is empty";
    ROS_WARN_STREAM(message);
    return mbf_msgs::GetPathResult::NO_PATH_FOUND;
  }

  cost = astar_.getLength(waypoints);

  // 回退可视化用的走廊（求解失败时 rviz 仍能看到）
  corridor_ = sfc_.getCorridor(waypoints, static_cast<float>(corridor_max_range_),
                               static_cast<float>(corridor_shrink_));

  // 走廊生成：sfc_test 自检与 MINCO 后端都需要；hlines 提到外层供后端消费
  std::vector<Eigen::MatrixX3d> hlines;
  const bool need_corridor = enable_sfc_test_ || traj_backend_ == 1;
  if (need_corridor && !sfc_pc_.empty() && waypoints.size() >= 2 &&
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

    size_t uncovered = 0;
    for (const Eigen::Vector2d& p : sfc_path)
    {
      bool covered = false;
      for (const Eigen::MatrixX3d& hp : hlines)
      {
        if ((hp * Eigen::Vector3d(p.x(), p.y(), 1.0)).maxCoeff() <= 1e-6)
        {
          covered = true;
          break;
        }
      }
      if (!covered)
        ++uncovered;
    }

    size_t obstacle_inside = 0;
    for (const Eigen::Vector2d& p : sfc_pc_)
    {
      for (const Eigen::MatrixX3d& hp : hlines)
      {
        if ((hp * Eigen::Vector3d(p.x(), p.y(), 1.0)).maxCoeff() < -1e-6)
        {
          ++obstacle_inside;
          break;
        }
      }
    }

    const long sfc_us =
      std::chrono::duration_cast<std::chrono::microseconds>(pt.tD1 - pt.tD0).count();
    if (uncovered != 0)
      ROS_WARN("[%s] sfc_test: %zu waypoints outside every corridor", name_.c_str(), uncovered);
    if (obstacle_inside != 0)
      ROS_WARN("[%s] sfc_test: %zu obstacle points inside corridors", name_.c_str(), obstacle_inside);

    if (enable_sfc_test_)
      publishSfcTest(hlines);
  }

  std::vector<Eigen::Vector2f> sampled;
  int backend_used = 0;  // 0=折线回退, 1=MinimumSnap, 2=MINCO

  // ---- MINCO 后端：用 sfc_gen 半平面走廊 + 走廊/动力学/ESDF 罚项解光滑轨迹 ----
  if (traj_backend_ == 1)
  {
    if (hlines.size() < 2)
    {
      ROS_WARN("[%s] minco: corridor unavailable (hlines=%zu), fallback to MinimumSnap",
               name_.c_str(), hlines.size());
    }
    else
    {
      Eigen::Matrix<double, 2, 3> headPVA;
      headPVA.col(0) = Eigen::Vector2d(plan_start.pose.position.x, plan_start.pose.position.y);
      headPVA.col(1).setZero();
      headPVA.col(2).setZero();

      // 投影热启动：起点位置仍用机器人实际位姿（走廊硬约束锚在它上面），
      // 但速度/加速度承接上一条轨迹在机器人处的投影点。
      // 否则每次重规划都等于命令机器人从静止重新起步：重规划频率一高，
      // 本地规划器的参考时钟每周期都被归零、只能走在轨迹开头，机器人就爬行。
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
          if (minco_max_vel_ > 0.0 && vel_norm > minco_max_vel_)
            headPVA.col(1) *= (minco_max_vel_ / vel_norm);
          const double acc_norm = headPVA.col(2).norm();
          if (minco_max_acc_ > 0.0 && acc_norm > minco_max_acc_)
            headPVA.col(2) *= (minco_max_acc_ / acc_norm);

          warm_started = true;
          ROS_INFO_THROTTLE(1.0, "[%s] minco warm start: dist=%.3f |v|=%.2f |a|=%.2f age=%.2f",
                            name_.c_str(), proj_dist, headPVA.col(1).norm(),
                            headPVA.col(2).norm(),
                            (ros::Time::now() - last_traj_stamp_).toSec());
        }
      }
      if (!warm_started)
      {
        ROS_INFO_THROTTLE(1.0, "[%s] minco warm start off: has=%d age=%.2f",
                          name_.c_str(), static_cast<int>(has_last_traj_),
                          has_last_traj_
                            ? (ros::Time::now() - last_traj_stamp_).toSec() : -1.0);
      }
      Eigen::Matrix<double, 2, 3> tailPVA;
      tailPVA.col(0) = Eigen::Vector2d(goal_used.pose.position.x, goal_used.pose.position.y);
      tailPVA.col(1).setZero();
      tailPVA.col(2).setZero();

      Eigen::VectorXd magnitudeBounds(2);
      magnitudeBounds << minco_max_vel_, minco_max_acc_;
      Eigen::VectorXd penaltyWeights(4);
      penaltyWeights << minco_pos_weight_, minco_vel_weight_,
                        minco_acc_weight_, minco_esdf_weight_;

      pt.tE0 = std::chrono::steady_clock::now();  // MINCO setup 开始
      const bool setup_ok = minco_opt_.setup(
        minco_time_weight_, headPVA, tailPVA, hlines,
        minco_length_per_piece_, minco_smooth_eps_, minco_integral_res_,
        magnitudeBounds, penaltyWeights, minco_max_iter_,
        esdf_field_, minco_safe_distance_);
      pt.tE1 = std::chrono::steady_clock::now();  // MINCO setup 结束

      Trajectory<5> minco_traj;
      double minco_cost = 0.0;
      pt.tC0 = std::chrono::steady_clock::now();  // 轨迹求解开始
      if (setup_ok)
        minco_cost = minco_opt_.optimize(minco_traj, minco_rel_cost_tol_);
      pt.tC1 = std::chrono::steady_clock::now();  // 轨迹求解结束

      if (cancel_requested_.load())
      {
        message = name_ + ": Cancel plan";
        return mbf_msgs::GetPathResult::CANCELED;
      }

      const int minco_pieces = minco_traj.getPieceNum();
      if (setup_ok && minco_pieces > 0)
      {
        Eigen::MatrixXd xs(minco_pieces, 6);
        Eigen::MatrixXd ys(minco_pieces, 6);
        std::vector<double> seg_times(static_cast<size_t>(minco_pieces));
        for (int k = 0; k < minco_pieces; ++k)
        {
          const Piece<5>& pc = minco_traj[k];
          const Piece<5>::CoefficientMat& cm = pc.getCoeffMat();
          xs.row(k) = cm.row(0);  // col0=最高次，与 DxPolynomialTrajectory 约定一致
          ys.row(k) = cm.row(1);
          seg_times[static_cast<size_t>(k)] = pc.getDuration();
        }

        // MINCO 系数已是段内物理秒基，normT 必须为 false
        if (buildTrajectoryPlan(xs, ys, seg_times, trajectory_samples_, false,
                                plan_start, goal_used, frame, plan, sampled))
        {
          cost = astar_.getLength(sampled);
          backend_used = 2;

          std::vector<geometry_msgs::PoseStamped> smooth_poses;
          std::vector<Eigen::Vector2f> smooth_pts;
          if (buildTrajectoryPlan(xs, ys, seg_times, 11, false,
                                  plan_start, goal_used, frame, smooth_poses, smooth_pts))
          {
            publishSmoothTraj(smooth_poses, start.header);
          }

          publishPolynomialTraj(xs, ys, seg_times, false, plan_start, frame);

          // 存下本条轨迹供下一次重规划做投影热启动
          last_traj_ = minco_traj;
          last_traj_stamp_ = ros::Time::now();
          last_goal_ = goal_xy;
          has_last_traj_ = true;

          ROS_INFO("[%s] minco: pieces=%d cost=%.3f",
                   name_.c_str(), minco_pieces, minco_cost);
        }
        else
        {
          ROS_WARN("[%s] minco: sampling failed, fallback to MinimumSnap", name_.c_str());
        }
      }
      else
      {
        ROS_WARN("[%s] minco: setup=%d pieces=%d, fallback to MinimumSnap",
                 name_.c_str(), static_cast<int>(setup_ok), minco_pieces);
      }
    }
  }

  // ---- Minimum Snap 后端：从简化路径解平滑轨迹 ----
  MinimumSnap::SolveInput input;
  input.setPath(waypoints);                        // 终点自动设 vxvy=0（到点停车）
  input.setMaxSpeed(static_cast<float>(snap_max_speed_));
  input.setMaxAcc(static_cast<float>(snap_acc_));
  input.setMaxCorridorRange(static_cast<float>(corridor_max_range_));
  input.setCorridorShrink(static_cast<float>(corridor_shrink_));
  input.setCollisionCheckIter(snap_iter_);
  input.setNormTime(snap_norm_time_);
  input.setBackend(static_cast<MinimumSnap::Backend>(ms_backend_));
  MinimumSnap::SolveOutput traj;
  if (backend_used == 0)
  {
    pt.tC0 = std::chrono::steady_clock::now();  // 轨迹生成开始
    traj = ms_.solve(input);
    pt.tC1 = std::chrono::steady_clock::now();  // 轨迹生成结束
  }

  if (cancel_requested_.load())
  {
    message = name_ + ": Cancel plan";
    return mbf_msgs::GetPathResult::CANCELED;
  }

  if (traj.success && traj.path.size() >= 2 &&
      buildTrajectoryPlan(traj.coefficients.first, traj.coefficients.second,
                          traj.timeAllocated, trajectory_samples_, snap_norm_time_,
                          plan_start, goal_used, frame, plan, sampled))
  {
    // 成功：高分辨率采样轨迹作为 plan（pid 跟随 + rviz 观察）
    cost = astar_.getLength(sampled);

    // 平滑轨迹（多项式每段11点）→ ~<name>/traj_smooth，供 MPC 后续订阅
    std::vector<geometry_msgs::PoseStamped> smooth_poses;
    std::vector<Eigen::Vector2f> smooth_pts;
    if (buildTrajectoryPlan(traj.coefficients.first, traj.coefficients.second,
                            traj.timeAllocated, 11, snap_norm_time_,
                            plan_start, goal_used, frame, smooth_poses, smooth_pts))
    {
      publishSmoothTraj(smooth_poses, start.header);
    }

    // 多项式系数（段内物理秒基）→ ~<name>/traj_poly，供 MPC 直接求值
    publishPolynomialTraj(traj, plan_start, frame);

    // 求解迭代实际使用的飞行走廊 → ~<name>/corridors
    publishCorridors(traj.corridor);
    backend_used = 1;
  }
  else if (backend_used == 0)
  {
    // 后端失败/超时（或采样失败）→ 回退普通折线，保证规划不中断
    fillPoses(waypoints, {}, plan_start, goal_used, frame, plan, true);
    cost = astar_.getLength(waypoints);
    publishCorridors(corridor_.corridor);
  }

  pt.waypoints = waypoints.size();
  pt.plan_pts = plan.size();
  pt.backend = backend_used;

  const std::vector<Eigen::Vector2f>& backend_pts =
    (backend_used == 2) ? sampled : traj.path;
  ROS_INFO_THROTTLE(1.0, "[%s] plan pts=%zu waypoints=%zu backend=%s trajPts=%zu traj0=(%.2f,%.2f)",
                    name_.c_str(), plan.size(), waypoints.size(),
                    PlanTimer::backendName(backend_used),
                    backend_pts.size(),
                    backend_pts.empty() ? 0.f : backend_pts.front().x(),
                    backend_pts.empty() ? 0.f : backend_pts.front().y());

  publishPlan(plan);

  message = "OK";
  return mbf_msgs::GetPathResult::SUCCESS;
}

void DxGlobalPlanner::publishPlan(const std::vector<geometry_msgs::PoseStamped>& plan)
{
  if (!plan_pub_ || plan.empty())
    return;
  nav_msgs::Path path_msg;
  path_msg.header = plan.front().header;  // frame_id / stamp 与起始 pose 一致
  path_msg.poses = plan;
  plan_pub_.publish(path_msg);
}

void DxGlobalPlanner::publishCorridors(const std::vector<SfcSquare::PointPair>& corridor)
{
  if (!corridor_pub_ || corridor.empty())
    return;

  const std::string& frame = map_frame_;
  visualization_msgs::MarkerArray markers;
  markers.markers.reserve(corridor.size());

  for (size_t i = 0; i < corridor.size(); ++i)
  {
    const auto& pp = corridor[i];  // (x0, y0, x1, y1)
    visualization_msgs::Marker m;
    m.header.frame_id = frame;
    m.header.stamp = ros::Time::now();
    m.ns = "corridors";
    m.id = static_cast<int>(i);
    m.type = visualization_msgs::Marker::LINE_STRIP;
    m.action = visualization_msgs::Marker::ADD;
    m.pose.orientation.w = 1.0;
    m.scale.x = 0.05;                       // 线宽
    m.color.r = 0.0f; m.color.g = 1.0f; m.color.b = 0.8f; m.color.a = 0.9f;
    m.lifetime = ros::Duration(0.5);        // 半秒后自动清除，不叠加历史走廊

    auto point = [](float x, float y) {
      geometry_msgs::Point p;
      p.x = x; p.y = y; p.z = 0.0;
      return p;
    };
    // 闭合矩形用 LINE_STRIP 需要 5 个点（首尾重合）
    m.points = {point(pp[0], pp[1]), point(pp[2], pp[1]),
                point(pp[2], pp[3]), point(pp[0], pp[3]),
                point(pp[0], pp[1])};
    markers.markers.push_back(std::move(m));
  }
  corridor_pub_.publish(markers);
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

  // 上次多发、这次不再需要的多边形要显式删除（常驻 marker 不会自己过期）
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
  msg.poses = poses;  // 起点沿用 start.header（含 time_from_start）
  traj_smooth_pub_.publish(msg);
}

void DxGlobalPlanner::publishPolynomialTraj(const MinimumSnap::SolveOutput& traj,
                                            const geometry_msgs::PoseStamped& start,
                                            const std::string& frame)
{
  if (!traj.success)
    return;
  publishPolynomialTraj(traj.coefficients.first, traj.coefficients.second,
                        traj.timeAllocated, snap_norm_time_, start, frame);
}

void DxGlobalPlanner::publishPolynomialTraj(const Eigen::MatrixXd& xs,
                                            const Eigen::MatrixXd& ys,
                                            const std::vector<double>& segTimes,
                                            bool normT,
                                            const geometry_msgs::PoseStamped& start,
                                            const std::string& frame)
{
  if (!traj_poly_pub_)
    return;

  // xs/ys 为 [N, order]，col0=最高次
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

  // normT=false 时系数已是段内物理秒基，直接用；
  // normT=true 时为段内归一化 τ∈[0,1] 基，列 j 对应幂次 m=order-1-j，
  // 换算成物理秒基需除以 T^m。
  auto push = [&](double c, int j, double T) {
    const int m = order - 1 - j;
    const double s = (normT && T > 0.0) ? std::pow(T, m) : 1.0;
    msg.coefficients.push_back(c / s);
  };

  for (int k = 0; k < segments; ++k)
  {
    const double T = segTimes[static_cast<size_t>(k)];
    for (int j = 0; j < order; ++j) push(xs(k, j), j, T);  // 段 k 的 x 系数（高→低）
    for (int j = 0; j < order; ++j) push(ys(k, j), j, T);  // 段 k 的 y 系数（高→低）
  }

  traj_poly_pub_.publish(msg);
}

bool DxGlobalPlanner::buildTrajectoryPlan(const Eigen::MatrixXd& xs, const Eigen::MatrixXd& ys,
                                          const std::vector<double>& segTimes, int div, bool normT,
                                          const geometry_msgs::PoseStamped& start,
                                          const geometry_msgs::PoseStamped& goal,
                                          const std::string& frame,
                                          std::vector<geometry_msgs::PoseStamped>& plan,
                                          std::vector<Eigen::Vector2f>& sampled)
{
  // 校验：每段系数数量一致，且与时间分段数量匹配（分段的 rows 数 = 时间数）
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
      // 前段的最后一点与后段起点重合，去掉以去重（末尾段保留终点）
      if (k + 1 < xs.rows() && i == div)
        continue;

      // 多项式系数按幂次从高到低存放，Horner 求值。
      // normT=true 时系数是段内归一化 τ∈[0,1] 基，求值不复乘段时长；
      // 时间戳始终按物理时间累加（与 normT 无关）。
      const double t = normT ? (i / static_cast<double>(div))
                             : (i / static_cast<double>(div)) * T;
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
      // 中间点朝向指向下一个轨迹点
      const float dx = pts[i + 1].x() - pts[i].x();
      const float dy = pts[i + 1].y() - pts[i].y();
      pose.pose.orientation = yawToQuat(std::atan2(dy, dx));
    }
    else
    {
      // 终点保留 goal 期望姿态，可选钉到精确目标坐标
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
  // 取消后旧轨迹不再代表机器人的运动意图，热启动必须失效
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

  // ESDF 语义：distance 为格心到最近障碍的欧氏距离(米)，障碍格 ≈ 0。
  // 阈值内 → 墙(0)，其余自由(255)。同一阈值也交给 A* 作硬碰撞判据。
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
  if (enable_sfc_test_ || traj_backend_ == 1)
  {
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
  }

  // v1 每次规划整图重建（setMap 重新分配 occMap/costMap/nodeMap）。
  // TODO(wjr) 优化：尺寸不变时只在已分配的 occMap 上就地刷值，省去每帧分配。
  astar_.setMap(static_cast<int>(w), static_cast<int>(h), occupancy_mask_.data());
  astar_.setMaskNumLayers(mask_num_layers_);
  // 代价地图直接来自 ESDF 距离：cost = 1/d + 1，不再自造 1/d 势场
  astar_.setDistanceField(snap.distance, static_cast<int>(w), static_cast<int>(h), thr);

  // 同一张 0=墙 图喂给后端方形走廊生成器，坐标系与 YAstar 一致（世界系，原点=地图原点）
  sfc_.setMap(static_cast<int>(w), static_cast<int>(h), occupancy_mask_.data(),
              static_cast<float>(res), Eigen::Vector2f(static_cast<float>(ox), static_cast<float>(oy)));
  // Minimum Snap 内部复用同一张图（含碰撞检测），坐标系同为世界系
  ms_.setMap(sfc_.map, static_cast<float>(res),
             static_cast<float>(ox), static_cast<float>(oy));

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

// 导出给 pluginlib：base_class_type 必须与 MBF 的加载器完全一致
PLUGINLIB_EXPORT_CLASS(dx_global_planner::DxGlobalPlanner, mbf_costmap_core::CostmapPlanner)