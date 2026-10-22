//
// Created by root on 2026/9/13.
//

#ifndef DX_GLOBAL_PLANNER_DX_GLOBAL_PLANNER_H_
#define DX_GLOBAL_PLANNER_DX_GLOBAL_PLANNER_H_

#include <atomic>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include <boost/shared_ptr.hpp>
#include <costmap_2d/costmap_2d_ros.h>
#include <dx_global_planner/DxPolynomialTrajectory.h>
#include <dx_map_server/EsdfMap.h>
#include <geometry_msgs/PoseStamped.h>
#include <mbf_costmap_core/costmap_planner.h>
#include <nav_msgs/Path.h>
#include <ros/console.h>
#include <ros/publisher.h>
#include <ros/subscriber.h>
#include <visualization_msgs/MarkerArray.h>

#include "minimumSnap.hpp"
#include "optimizer.hpp"
#include "sfcSquare.hpp"
#include "yastar.hpp"

namespace dx_global_planner
{
class DxGlobalPlanner : public mbf_costmap_core::CostmapPlanner
{
public:
  DxGlobalPlanner();
  ~DxGlobalPlanner() override;

  void initialize(std::string name, costmap_2d::Costmap2DROS* costmap_ros) override;

  uint32_t makePlan(const geometry_msgs::PoseStamped& start,
                    const geometry_msgs::PoseStamped& goal,
                    double tolerance,
                    std::vector<geometry_msgs::PoseStamped>& plan,
                    double& cost,
                    std::string& message) override;

  /// MBF 取消回调：置位取消标志。search() 是阻塞式，取消在搜索结束后才生效
  bool cancel() override;

private:
  ros::NodeHandle pnh_;

  /**@brief 参数加载模板
     * **/
  template <typename T>
  T load_param(const std::string& name, const T& default_value)
  {
    T value{};
    if (!pnh_.param(name, value, default_value))
    {
      std::ostringstream fallback;
      fallback << default_value;
      ROS_WARN(
        "map_server: parameter '%s' not set, using default %s",
        name.c_str(),
        fallback.str().c_str()
      );
    }
    return value;
  }

  // ESDF 单帧快照：订阅回调里构造，规划线程只读
  struct EsdfSnapshot
  {
    std::string frame_id;
    float resolution{0.f};
    float origin_x{0.f};
    float origin_y{0.f};
    unsigned int width{0};
    unsigned int height{0};
    std::vector<float> distance;
  };
  using EsdfSnapshotPtr = boost::shared_ptr<const EsdfSnapshot>;

  // 订阅 ESDF 话题，构造一帧快照并原子替换
  void esdfCallback(const dx_map_server::EsdfMap::ConstPtr& msg);

  // 取最新快照；尚未收到返回空
  EsdfSnapshotPtr snapshotEsdf() const;



  // 真正的初始化；幂等
  bool initializeImpl();

  // 把 ESDF 快照转成 YAstar「0=墙」的 u_char 图；返回 false 表示地图不可用
  bool refreshMap(const EsdfSnapshot& snap);

  // 世界坐标 → 栅格；越界返回 false
  bool cellOf(double x, double y, int& cx, int& cy) const;

  // 在 radius 内找离 (x,y) 最近的非障碍栅格格心；找到返回 true 并写回 nx,ny
  bool findNearestFreeCell(float x, float y, float radius, float& nx, float& ny);

  static geometry_msgs::Quaternion yawToQuat(double yaw);

  // 发布全局路径（~<name>/plan，供 rviz 查看）
  void publishPlan(const std::vector<geometry_msgs::PoseStamped>& plan);

  // 发布方形走廊（~<name>/corridors，MarkerArray，供 rviz 查看）
  void publishCorridors(const std::vector<SfcSquare::PointPair>& corridor);

  // 发布 sfc_gen::convexCover 生成的半平面走廊（~<name>/sfc_test，MarkerArray，供 rviz 查看）
  void publishSfcTest(const std::vector<Eigen::MatrixX3d>& hlines);

  // 发布平滑轨迹（~<name>/traj_smooth，供未来 MPC 控制器订阅/观察）
  void publishSmoothTraj(const std::vector<geometry_msgs::PoseStamped>& poses, const std_msgs::Header& header);

  // 发布多项式系数（~<name>/traj_poly，段内物理秒基，供 MPC 直接求值）
  void publishPolynomialTraj(const MinimumSnap::SolveOutput& traj,
                             const geometry_msgs::PoseStamped& start,
                             const std::string& frame);

  // 发布多项式系数（公共入口）；xs/ys 为 [N, order]，col0=最高次；
  // normT=true 表示系数是段内归一化 tau∈[0,1] 基，需按 T^m 换算成物理秒基。
  void publishPolynomialTraj(const Eigen::MatrixXd& xs, const Eigen::MatrixXd& ys,
                             const std::vector<double>& segTimes, bool normT,
                             const geometry_msgs::PoseStamped& start,
                             const std::string& frame);

  // 把 MinimumSnap 多项式系数按 div 细分重采样成稠密轨迹点 + 时间，
  // 并组 plan；sample 出点集存 sampled 供 cost 计算。
  // normT 为 true 时系数是段内归一化 τ∈[0,1] 基，求值用 τ=i/div（不复乘段时长）
  bool buildTrajectoryPlan(const Eigen::MatrixXd& xs, const Eigen::MatrixXd& ys,
                           const std::vector<double>& segTimes, int div, bool normT,
                           const geometry_msgs::PoseStamped& start, const geometry_msgs::PoseStamped& goal,
                           const std::string& frame, std::vector<geometry_msgs::PoseStamped>& plan,
                           std::vector<Eigen::Vector2f>& sampled);

  // 把路径点组计划姿态（中间点 yaw 指向前方，终点用 goal 姿态；times 空则 stamp 用 start）
  static void fillPoses(const std::vector<Eigen::Vector2f>& pts, const std::vector<double>& times,
                        const geometry_msgs::PoseStamped& start, const geometry_msgs::PoseStamped& goal,
                        const std::string& frame, std::vector<geometry_msgs::PoseStamped>& plan,
                        bool snapLastToGoal);

  // ---- 接线/状态 ----
  std::string name_;
  bool initialized_{false};
  std::atomic<bool> cancel_requested_{false};

  // ESDF 订阅与最新快照
  ros::Subscriber esdf_sub_;
  mutable std::mutex esdf_mutex_;
  EsdfSnapshotPtr esdf_latest_;

  // 算法对象（组合，不继承）
  YAstar astar_;

  // 后端方形走廊生成器（为 Minimum Snap/QP 轨迹优化提供凸约束）
  SfcSquare sfc_;
  SfcSquare::CorridorOutput corridor_;  // 最近一次规划算出的方形走廊（求解失败回退时可视化用）

  // 后端轨迹优化：Minimum Snap（内部自带 SfcSquare，走廊由求解过程维护）
  MinimumSnap ms_;

  // 后端轨迹优化：2D MINCO + 走廊/动力学/ESDF 罚项（L-BFGS）
  optimizer::Optimizer minco_opt_;
  // 每帧 ESDF 更新时重建一次的查询视图，供 MINCO 罚项使用
  std::shared_ptr<const optimizer::EsdfField> esdf_field_;

  // 上一条 MINCO 轨迹，供下一次重规划做投影热启动（承接速度/加速度）
  Trajectory<5> last_traj_;
  ros::Time last_traj_stamp_;
  Eigen::Vector2d last_goal_{0.0, 0.0};
  bool has_last_traj_{false};

  // ---- 参数 ----
  double cost_weight_{1.0};               // 代价权重
  double occ_threshold_{0.5};             // YAstar 占用阈值
  int mask_num_layers_{1};                // 掩码层数，给后续雷达掩码预留
  double simplify_threshold_{0.1};        // 路径化简阈值(米)
  double corridor_max_range_{5.0};        // 方形走廊最大边长(米)，有界以免扩张整图
  double corridor_shrink_{0.0};           // 方形走廊内收(米)

  // sfc_gen::convexCover 测试开关与参数
  bool enable_sfc_test_{false};
  double sfc_progress_{0.8};
  double sfc_range_{1.5};
  int sfc_point_stride_{3};

  // ---- ESDF 地图 ----
  std::string esdf_topic_{"/dx_map_server/esdf"};  // ESDF 话题
  float obstacle_distance_threshold_{0.f};         // distance < 此值记为墙；<=0 时取 0.5*resolution

  // Minimum Snap 求解参数
  int snap_order_{6};                     // 多项式阶数(建议5~6稳定)
  int snap_max_dx_{3};                    // 最大导数阶数
  double snap_max_speed_{5.0};            // 时间分配用最大速度(m/s)
  double snap_acc_{2.0};                  // 时间分配用最大加速度(m/s²)
  double snap_time_limit_{0.5};           // 求解时间上限(秒)，防止拖慢规划线程
  int snap_iter_{6};                      // 碰撞迭代次数(插点+收缩走廊，ridge 提速后可给足)
  int ms_backend_{1};                     // 1=OSQPCorridor, 2=OSQPPath, 3=Close
  bool snap_norm_time_{true};             // 段内归一化时间：消除远距离时长带来的数值病态
  int trajectory_samples_{40};            // 高分辨率采样：每段再细分采样数
  bool snap_start_enabled_{true};         // 起点被占时是否吸附到最近自由格
  double snap_start_search_radius_{0.5};  // 吸附搜索半径(米)
  bool snap_goal_enabled_{true};          // 终点被占时是否吸附到最近自由格
  double snap_goal_search_radius_{1.0};   // 终点吸附搜索半径(米)，敌方占一片时要够大

  // ---- MINCO 后端参数 ----
  int traj_backend_{0};                   // 0=MinimumSnap(默认), 1=MINCO
  double minco_time_weight_{10.0};        // rho，时间正则权重
  double minco_pos_weight_{100.0};        // 走廊半平面罚权重
  double minco_vel_weight_{10.0};         // 速度罚权重
  double minco_acc_weight_{10.0};         // 加速度罚权重
  double minco_esdf_weight_{100.0};       // ESDF 距离罚权重
  double minco_safe_distance_{0.3};       // ESDF 罚阈值(米)，必须 > 0
  double minco_smooth_eps_{1.0e-2};       // smoothedL1 的平滑带 mu
  int minco_integral_res_{16};            // 每段采样区间数
  double minco_length_per_piece_{1.0};    // 每条走廊切成的段长(米)
  int minco_max_iter_{500};               // L-BFGS 迭代上限
  double minco_rel_cost_tol_{1.0e-3};     // L-BFGS 代价相对下降收敛阈值
  double minco_max_vel_{5.0};             // 速度罚上限(m/s)
  double minco_max_acc_{2.0};             // 加速度罚上限(m/s²)
  double minco_continuity_threshold_{0.3};  // 投影热启动的距离阈值(m)，超出则退回静止启动
  double minco_traj_validity_{2.0};         // 上一条轨迹的有效期(s)
  double minco_proj_resolution_{0.02};      // 投影粗搜的时间分辨率(s)

  // ---- 地图几何缓存 ----
  unsigned int map_w_{0};
  unsigned int map_h_{0};
  double map_origin_x_{0.0};
  double map_origin_y_{0.0};
  double map_resolution_{0.05};
  std::string map_frame_{"map"};            // 地图坐标系，来自 ESDF header

  std::vector<unsigned char> occupancy_mask_;  // 传给 YAstar::setMap 的缓冲（0=墙，255=自由）

  // ---- SFC 测试用障碍表面点缓存 ----
  std::vector<Eigen::Vector2d> sfc_pc_;
  Eigen::Vector2d sfc_low_{0.0, 0.0};
  Eigen::Vector2d sfc_high_{0.0, 0.0};

  // 发布器（~<name>/plan、~<name>/corridors、~<name>/sfc_test、~<name>/traj_smooth、~<name>/traj_poly）
  ros::Publisher plan_pub_;
  ros::Publisher corridor_pub_;
  ros::Publisher sfc_test_pub_;

  // 上次发布的 sfc_test marker 数量，用于删除常驻 marker 中多出来的 id
  int sfc_test_marker_count_{0};
  ros::Publisher traj_smooth_pub_;
  ros::Publisher traj_poly_pub_;

  // traj_poly 消息的自增 id
  uint32_t traj_id_{0};

  // 每次规划耗时日志（debug/<YYYYMMDD_HHMMSS>.log）
  std::ofstream log_stream_;
};

}  // namespace dx_global_planner

#endif  // DX_GLOBAL_PLANNER_DX_GLOBAL_PLANNER_H_