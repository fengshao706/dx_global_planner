# DxPolynomialTrajectory.msg
# dx_global_planner -> MPC：最小 snap 分段多项式轨迹
#
# 每段为 order 个系数的多项式，2 维 (x, y)，系数从高次到低次：
#   p(t) = c_{order-1}*t^{order-1} + ... + c_1*t + c_0
#
# 展平布局（长度 = N * 2 * order）：
#   [seg0_x(高->低), seg0_y(高->低), seg1_x(高->低), seg1_y(高->低), ...]
#
# 消费者求值约定：
#   - N = durations.size()；order = coefficients.size() / (2 * N)
#   - 系数为「段内物理秒基」：段 k 的局部时间
#       tau = t - (start_time + sum_{i<k} durations[i])  ∈ [0, durations[k]]
#   - 段 k 的 x 系数 = coefficients[k*2*order .. k*2*order+order-1]（高->低），
#     紧随其后的 order 个为 y 系数

# frame_id = 全局系；stamp = 发布时刻
std_msgs/Header header

# 自增计数，用于消费者检测更新
uint32 trajectory_id

# 轨迹起点绝对时间 T0（= 规划起始时刻）
time start_time

# 长度 N，每段时长 (s)
float64[] durations

# 长度 N*2*order，布局见上
float64[] coefficients
