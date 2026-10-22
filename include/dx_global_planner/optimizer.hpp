//
// Created by root on 2026/10/6.
//

#ifndef DX_GLOBAL_PLANNER_OPTIMIZER_HPP
#define DX_GLOBAL_PLANNER_OPTIMIZER_HPP

#include "minco.hpp"
#include "geo_utils.hpp"
#include "utils/trajectory.hpp"
#include "utils/lbfgs.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

namespace optimizer
{
  // ESDF 查询对象：持有整图距离场，提供距离与解析梯度。
  // distance 为格心到最近障碍的欧氏距离(米)，障碍格 ≈ 0，无符号。
  // 查询采用 3x3 邻域的可分离一维二次插值，距离与梯度均 C1 连续。
  class EsdfField
  {
  public:
    EsdfField() = default;

    EsdfField(const double& resolution,
              const double& originX,
              const double& originY,
              const int& width,
              const int& height,
              const std::vector<float>& distance)
      : res(resolution), ox(originX), oy(originY), w(width), h(height), dist(distance)
    {
    }

    inline bool valid() const
    {
      return res > 0.0 && w > 0 && h > 0 && dist.size() == static_cast<size_t>(w) * h;
    }

    inline bool query(const double& x,
                      const double& y,
                      double& d,
                      Eigen::Vector2d& grad) const
    {
      if (!valid() || !std::isfinite(x) || !std::isfinite(y))
      {
        return false;
      }

      const double gx = (x - ox) / res - 0.5;
      const double gy = (y - oy) / res - 0.5;
      const int cx = static_cast<int>(std::floor(gx));
      const int cy = static_cast<int>(std::floor(gy));

      // 3x3 邻域需要留一格边界，否则退化为最近格：只给距离，梯度置零
      if (cx < 1 || cy < 1 || cx > w - 2 || cy > h - 2)
      {
        const int ix = std::min(std::max(cx, 0), w - 1);
        const int iy = std::min(std::max(cy, 0), h - 1);
        d = dist[static_cast<size_t>(iy) * w + ix];
        grad.setZero();
        return true;
      }

      const double tx = gx - cx;
      const double ty = gy - cy;

      const size_t base = static_cast<size_t>(cy - 1) * w + (cx - 1);
      const double v00 = dist[base];
      const double v01 = dist[base + 1];
      const double v02 = dist[base + 2];
      const double v10 = dist[base + w];
      const double v11 = dist[base + w + 1];
      const double v12 = dist[base + w + 2];
      const double v20 = dist[base + 2 * w];
      const double v21 = dist[base + 2 * w + 1];
      const double v22 = dist[base + 2 * w + 2];

      // 二次插值系数：f(t) = a*t^2 + b*t + c，t = -1/0/1 分别对应左/中/右
      const double a0 = 0.5 * (v00 + v02 - 2.0 * v01);
      const double b0 = 0.5 * (v02 - v00);
      const double a1 = 0.5 * (v10 + v12 - 2.0 * v11);
      const double b1 = 0.5 * (v12 - v10);
      const double a2 = 0.5 * (v20 + v22 - 2.0 * v21);
      const double b2 = 0.5 * (v22 - v20);

      // 三行先在 x 方向插值，再在 y 方向插值一次，得到距离
      const double val0 = a0 * tx * tx + b0 * tx + v01;
      const double val1 = a1 * tx * tx + b1 * tx + v11;
      const double val2 = a2 * tx * tx + b2 * tx + v21;

      const double ay = 0.5 * (val0 + val2 - 2.0 * val1);
      const double by = 0.5 * (val2 - val0);
      d = ay * ty * ty + by * ty + val1;
      grad(1) = (2.0 * ay * ty + by) / res;

      // x 方向导数：先逐行求导，再在 y 方向插值，得到解析梯度
      const double g0 = 2.0 * a0 * tx + b0;
      const double g1 = 2.0 * a1 * tx + b1;
      const double g2 = 2.0 * a2 * tx + b2;
      const double agx = 0.5 * (g0 + g2 - 2.0 * g1);
      const double bgx = 0.5 * (g2 - g0);
      grad(0) = (agx * ty * ty + bgx * ty + g1) / res;

      return true;
    }

  private:
    double res{0.0};
    double ox{0.0};
    double oy{0.0};
    int w{0};
    int h{0};
    std::vector<float> dist;
  };

  class Optimizer
  {
  public:
    typedef Eigen::Matrix2Xd PolyhedronV;
    typedef Eigen::MatrixX3d PolyhedronH;
    typedef std::vector<PolyhedronV> PolyhedraV;
    typedef std::vector<PolyhedronH> PolyhedraH;

    // 罚项分项积分值，仅用于诊断（term == nullptr 时不做任何统计）
    struct PenaltyTerms
    {
      double pos = 0.0;
      double vel = 0.0;
      double acc = 0.0;
      double esdf = 0.0;
    };

    // magnitudeBounds = [v_max, a_max]^T
    // penaltyWeights = [pos_weight, vel_weight, acc_weight, esdf_weight]^T
    inline bool setup(const double& timeWeight,
                      const Eigen::Matrix<double, 2, 3>& initialPVA,
                      const Eigen::Matrix<double, 2, 3>& terminalPVA,
                      const PolyhedraH& safeCorridor,
                      const double& lengthPerPiece,
                      const double& smoothingFactor,
                      const int& integralResolution,
                      const Eigen::VectorXd& magnitudeBounds,
                      const Eigen::VectorXd& penaltyWeights,
                      const int& maxIterations,
                      const std::shared_ptr<const EsdfField>& esdfField,
                      const double& safeDistance)
    {
      if (safeCorridor.empty())
      {
        return false;
      }
      if (penaltyWeights.size() < 4)
      {
        return false;
      }

      rho = timeWeight; //时间项权重
      headPVA = initialPVA; //起点
      tailPVA = terminalPVA; //终点

      hPolytopes = safeCorridor;
      for (size_t i = 0; i < hPolytopes.size(); i++)
      {
        const Eigen::ArrayXd norms =
          hPolytopes[i].leftCols<2>().rowwise().norm();
        hPolytopes[i].array().colwise() /= norms; //归一化
      }
      if (!processCorridor(hPolytopes, vPolytopes))
      {
        return false;
      }

      polyN = hPolytopes.size();
      smoothEps = smoothingFactor;
      integralRes = integralResolution;
      magnitudeBd = magnitudeBounds;
      penaltyWt = penaltyWeights;
      maxIter = maxIterations;
      esdf = esdfField;
      dSafe = safeDistance;
      allocSpeed = magnitudeBd(0) * 3.0;

      getShortestPath(headPVA.col(0), tailPVA.col(0),
                      vPolytopes, smoothEps, shortPath);
      const Eigen::Matrix2Xd deltas = shortPath.rightCols(polyN) - shortPath.leftCols(polyN);
      pieceIdx = (deltas.colwise().norm() / lengthPerPiece).cast<int>().transpose();
      pieceIdx.array() += 1;
      pieceN = pieceIdx.sum();

      temporalDim = pieceN;
      spatialDim = 0;
      vPolyIdx.resize(pieceN - 1);
      hPolyIdx.resize(pieceN);
      for (int i = 0, j = 0, k; i < polyN; i++)
      {
        k = pieceIdx(i);
        for (int l = 0; l < k; l++, j++)
        {
          if (l < k - 1)
          {
            vPolyIdx(j) = 2 * i;
            spatialDim += vPolytopes[2 * i].cols();
          }
          else if (i < polyN - 1)
          {
            vPolyIdx(j) = 2 * i + 1;
            spatialDim += vPolytopes[2 * i + 1].cols();
          }
          hPolyIdx(j) = i;
        }
      }

      // Setup for MINCO_S3NU and L-BFGS solver
      minco.setConditions(headPVA, tailPVA, pieceN);

      // Allocate temp variables
      points.resize(2, pieceN - 1);
      times.resize(pieceN);
      gradByPoints.resize(2, pieceN - 1);
      gradByTimes.resize(pieceN);
      partialGradByCoeffs.resize(6 * pieceN, 2);
      partialGradByTimes.resize(pieceN);

      return true;
    }

    inline double optimize(Trajectory<5>& traj,
                           const double& relCostTol)
    {
      Eigen::VectorXd x(temporalDim + spatialDim); //轨迹段数+所有内点参数总数
      Eigen::Map<Eigen::VectorXd> tau(x.data(), temporalDim); //优化器使用的时间变量
      Eigen::Map<Eigen::VectorXd> xi(x.data() + temporalDim, spatialDim); //空间变量

      setInitial(shortPath, allocSpeed, magnitudeBd(1), pieceIdx, points, times);
      backwardT(times, tau);
      backwardP(points, vPolyIdx, vPolytopes, xi);

      double minCostFunctional;
      lbfgs_params.mem_size = 256; //L-BFGS 近似 Hessian 所用的历史迭代次数，越大越精确但每步越慢
      lbfgs_params.past = 3; //代价下降速率的观测间隔，与 past 次之前的代价作比较
      lbfgs_params.min_step = 1.0e-32; //线搜索允许的最小步长，取极小值以免过早报错退出
      lbfgs_params.g_epsilon = 0.0; //置零以关闭梯度收敛判据，代价函数非光滑时该判据不可靠
      lbfgs_params.delta = relCostTol; //代价相对下降量的收敛阈值，由外部配置传入
      lbfgs_params.max_iterations = maxIter; //迭代次数上限，防止无解时占满规划线程

      int ret = lbfgs::lbfgs_optimize(x, //优化变量，入为初值，出为最优解
                                      minCostFunctional, //输出：收敛时的最优代价
                                      &Optimizer::costFunctional, //代价与梯度的回调，必须为静态函数才能退化成普通函数指针
                                      nullptr, //线搜索步长上界回调，置空则采用默认上界
                                      nullptr, //迭代进度回调，置空则不做任何上报
                                      this, //用户数据指针，供回调内部还原出本对象
                                      lbfgs_params); //L-BFGS 优化参数

      if (ret >= 0)
      {
        forwardT(tau, times);
        forwardP(xi, vPolyIdx, vPolytopes, points);
        minco.setParameters(points, times);
        minco.getTrajectory(traj);
      }
      else
      {
        traj.clear();
        minCostFunctional = INFINITY;
        std::cout << "Optimization Failed: "
          << lbfgs::lbfgs_strerror(ret)
          << std::endl;
      }

      return minCostFunctional;
    }

  private:
    minco::MINCO_S3NU minco;

    double rho;
    Eigen::Matrix<double, 2, 3> headPVA;
    Eigen::Matrix<double, 2, 3> tailPVA;

    PolyhedraV vPolytopes;
    PolyhedraH hPolytopes;
    Eigen::Matrix2Xd shortPath;

    Eigen::VectorXi pieceIdx;
    Eigen::VectorXi vPolyIdx;
    Eigen::VectorXi hPolyIdx;

    int polyN;
    int pieceN;

    int spatialDim;
    int temporalDim;

    double smoothEps;
    int integralRes;
    int maxIter;
    Eigen::VectorXd magnitudeBd;
    Eigen::VectorXd penaltyWt;
    double allocSpeed;
    std::shared_ptr<const EsdfField> esdf;
    double dSafe{0.0};

    lbfgs::lbfgs_parameter_t lbfgs_params;

    Eigen::Matrix2Xd points;
    Eigen::VectorXd times;
    Eigen::Matrix2Xd gradByPoints;
    Eigen::VectorXd gradByTimes;
    Eigen::MatrixX2d partialGradByCoeffs;
    Eigen::VectorXd partialGradByTimes;

    // 最近一次 costFunctional 的代价分项，仅用于诊断
    PenaltyTerms lastTerms;
    double lastEnergy{0.0};
    double lastTimeCost{0.0};

  private:
    static inline void forwardT(const Eigen::VectorXd& tau,
                                Eigen::VectorXd& T)
    {
      const int sizeTau = tau.size();
      T.resize(sizeTau);
      for (int i = 0; i < sizeTau; i++)
      {
        T(i) = tau(i) > 0.0
                 ? ((0.5 * tau(i) + 1.0) * tau(i) + 1.0)
                 : 1.0 / ((0.5 * tau(i) - 1.0) * tau(i) + 1.0);
      }
      return;
    }

    /**@brief forwardT 的逆变换，将物理时间 T 反解为无约束的优化变量 tau
     *@param T 物理时间，即每段轨迹的时长，恒大于 0
     *@param tau 输出的无约束时间变量，取值范围为全体实数
     * **/
    template <typename EIGENVEC>
    static inline void backwardT(const Eigen::VectorXd& T,
                                 EIGENVEC& tau)
    {
      const int sizeT = T.size(); //轨迹段数
      tau.resize(sizeT); //每段轨迹对应一个时间变量
      for (int i = 0; i < sizeT; i++) //逐段独立反解，段与段之间无耦合
      {
        tau(i) = T(i) > 1.0 //T = 1 是正反两个分支的分界点，对应 tau = 0
                   ? (sqrt(2.0 * T(i) - 1.0) - 1.0) //T > 1 时解 tau > 0 分支的二次方程，得到 tau = sqrt(2T - 1) - 1
                   : (1.0 - sqrt(2.0 / T(i) - 1.0)); //T <= 1 时解 tau <= 0 分支，得到 tau = 1 - sqrt(2/T - 1)
      }

      return;
    }

    template <typename EIGENVEC>
    static inline void backwardGradT(const Eigen::VectorXd& tau,
                                     const Eigen::VectorXd& gradT,
                                     EIGENVEC& gradTau)
    {
      const int sizeTau = tau.size();
      gradTau.resize(sizeTau);
      double denSqrt;
      for (int i = 0; i < sizeTau; i++)
      {
        if (tau(i) > 0)
        {
          gradTau(i) = gradT(i) * (tau(i) + 1.0);
        }
        else
        {
          denSqrt = (0.5 * tau(i) - 1.0) * tau(i) + 1.0;
          gradTau(i) = gradT(i) * (1.0 - tau(i)) / (denSqrt * denSqrt);
        }
      }

      return;
    }

    static inline void forwardP(const Eigen::VectorXd& xi,
                                const Eigen::VectorXi& vIdx,
                                const PolyhedraV& vPolys,
                                Eigen::Matrix2Xd& P)
    {
      const int sizeP = vIdx.size();
      P.resize(2, sizeP);
      Eigen::VectorXd q;
      for (int i = 0, j = 0, k, l; i < sizeP; i++, j += k)
      {
        l = vIdx(i);
        k = vPolys[l].cols();
        q = xi.segment(j, k).normalized().head(k - 1);
        P.col(i) = vPolys[l].rightCols(k - 1) * q.cwiseProduct(q) +
          vPolys[l].col(0);
      }
      return;
    }

    static inline double costTinyNLS(void* ptr,
                                     const Eigen::VectorXd& xi,
                                     Eigen::VectorXd& gradXi)
    {
      const int n = xi.size();
      const Eigen::Matrix2Xd& ovPoly = *(Eigen::Matrix2Xd*)ptr;

      const double sqrNormXi = xi.squaredNorm();
      const double invNormXi = 1.0 / sqrt(sqrNormXi);
      const Eigen::VectorXd unitXi = xi * invNormXi;
      const Eigen::VectorXd r = unitXi.head(n - 1);
      const Eigen::Vector2d delta = ovPoly.rightCols(n - 1) * r.cwiseProduct(r) +
        ovPoly.col(1) - ovPoly.col(0);

      double cost = delta.squaredNorm();
      gradXi.head(n - 1) = (ovPoly.rightCols(n - 1).transpose() * (2 * delta)).array() *
        r.array() * 2.0;
      gradXi(n - 1) = 0.0;
      gradXi = (gradXi - unitXi.dot(gradXi) * unitXi).eval() * invNormXi;

      const double sqrNormViolation = sqrNormXi - 1.0;
      if (sqrNormViolation > 0.0)
      {
        double c = sqrNormViolation * sqrNormViolation;
        const double dc = 3.0 * c;
        c *= sqrNormViolation;
        cost += c;
        gradXi += dc * 2.0 * xi;
      }

      return cost;
    }

    /**@brief forwardP 的逆运算，由物理路点 P 反解出无约束的空间变量 xi
     *@details xi为角点坐标的加权系数的编码形式
     *@param P 物理路点，2 x sizeP，每一列代表一个内点
     *@param vIdx 每个内点所对应的 V 多面体索引
     *@param vPolys V 多面体集合，每列为其顶点，且首列已被平移到原点
     *@param xi 输出的无约束空间变量，各内点按其所属多面体的顶点数依次拼接
     * **/
    template <typename EIGENVEC>
    static inline void backwardP(const Eigen::Matrix2Xd& P,
                                 const Eigen::VectorXi& vIdx,
                                 const PolyhedraV& vPolys,
                                 EIGENVEC& xi)
    {
      const int sizeP = P.cols(); //需要反解的内点数量

      double minSqrD;
      lbfgs::lbfgs_parameter_t tiny_nls_params;
      tiny_nls_params.past = 0;
      tiny_nls_params.delta = 1.0e-5; //以相对代价下降量作为收敛判据
      tiny_nls_params.g_epsilon = FLT_EPSILON; //梯度范数阈值
      tiny_nls_params.max_iterations = 128; //只需得到初值，限制迭代次数

      Eigen::Matrix2Xd ovPoly;
      for (int i = 0, j = 0, k, l; i < sizeP; i++, j += k) //j 为 xi 的写入位置，k 为当前多面体的顶点数
      {
        l = vIdx(i); //当前内点所属的 V 多面体索引
        k = vPolys[l].cols(); //该多面体的顶点数，同时也等于待求解的 xi 维数

        ovPoly.resize(2, k + 1); //拼装成 [P, v0, e1, ..., e_{k-1}] 供代价函数使用
        ovPoly.col(0) = P.col(i); //第 0 列为目标路点
        ovPoly.rightCols(k) = vPolys[l]; //其余各列为该多面体的锚点与边向量
        Eigen::VectorXd x(k);
        x.setConstant(sqrt(1.0 / k)); //初值取各分量相等的单位向量，即多面体中心附近
        lbfgs::lbfgs_optimize(x, //借助非线性最小二乘反解出 xi
                              minSqrD,
                              &Optimizer::costTinyNLS,
                              nullptr,
                              nullptr,
                              &ovPoly,
                              tiny_nls_params);

        xi.segment(j, k) = x; //写回 xi 的对应片段
      }

      return;
    }

    template <typename EIGENVEC>
    static inline void backwardGradP(const Eigen::VectorXd& xi,
                                     const Eigen::VectorXi& vIdx,
                                     const PolyhedraV& vPolys,
                                     const Eigen::Matrix2Xd& gradP,
                                     EIGENVEC& gradXi)
    {
      const int sizeP = vIdx.size();
      gradXi.resize(xi.size());

      double normInv;
      Eigen::VectorXd q, gradQ, unitQ;
      for (int i = 0, j = 0, k, l; i < sizeP; i++, j += k)
      {
        l = vIdx(i);
        k = vPolys[l].cols();
        q = xi.segment(j, k);
        normInv = 1.0 / q.norm();
        unitQ = q * normInv;
        gradQ.resize(k);
        gradQ.head(k - 1) = (vPolys[l].rightCols(k - 1).transpose() * gradP.col(i)).array() *
          unitQ.head(k - 1).array() * 2.0;
        gradQ(k - 1) = 0.0;
        gradXi.segment(j, k) = (gradQ - unitQ * unitQ.dot(gradQ)) * normInv;
      }

      return;
    }

    template <typename EIGENVEC>
    static inline void normRetrictionLayer(const Eigen::VectorXd& xi,
                                           const Eigen::VectorXi& vIdx,
                                           const PolyhedraV& vPolys,
                                           double& cost,
                                           EIGENVEC& gradXi)
    {
      const int sizeP = vIdx.size();
      gradXi.resize(xi.size());

      double sqrNormQ, sqrNormViolation, c, dc;
      Eigen::VectorXd q;
      for (int i = 0, j = 0, k; i < sizeP; i++, j += k)
      {
        k = vPolys[vIdx(i)].cols();

        q = xi.segment(j, k);
        sqrNormQ = q.squaredNorm();
        sqrNormViolation = sqrNormQ - 1.0;
        if (sqrNormViolation > 0.0)
        {
          c = sqrNormViolation * sqrNormViolation;
          dc = 3.0 * c;
          c *= sqrNormViolation;
          cost += c;
          gradXi.segment(j, k) += dc * 2.0 * q;
        }
      }

      return;
    }

    static inline bool smoothedL1(const double& x,
                                  const double& mu,
                                  double& f,
                                  double& df)
    {
      if (x < 0.0)
      {
        return false;
      }
      else if (x > mu)
      {
        f = x - 0.5 * mu;
        df = 1.0;
        return true;
      }
      else
      {
        const double xdmu = x / mu;
        const double sqrxdmu = xdmu * xdmu;
        const double mumxd2 = mu - 0.5 * x;
        f = mumxd2 * sqrxdmu * xdmu;
        df = sqrxdmu * ((-0.5) * xdmu + 3.0 * mumxd2 / mu);
        return true;
      }
    }

    // magnitudeBounds = [v_max, a_max]^T
    // penaltyWeights = [pos_weight, vel_weight, acc_weight, esdf_weight]^T
    static inline void attachPenaltyFunctional(const Eigen::VectorXd& T,
                                               const Eigen::MatrixX2d& coeffs,
                                               const Eigen::VectorXi& hIdx,
                                               const PolyhedraH& hPolys,
                                               const double& smoothFactor,
                                               const int& integralResolution,
                                               const Eigen::VectorXd& magnitudeBounds,
                                               const Eigen::VectorXd& penaltyWeights,
                                               const EsdfField* esdfField,
                                               const double& dSafe,
                                               double& cost,
                                               Eigen::VectorXd& gradT,
                                               Eigen::MatrixX2d& gradC,
                                               PenaltyTerms* term = nullptr)
    {
      const double velSqrMax = magnitudeBounds(0) * magnitudeBounds(0);
      const double accSqrMax = magnitudeBounds(1) * magnitudeBounds(1);

      const double weightPos = penaltyWeights(0);
      const double weightVel = penaltyWeights(1);
      const double weightAcc = penaltyWeights(2);
      const double weightEsdf = penaltyWeights(3);

      Eigen::Vector2d pos, vel, acc, jer;
      Eigen::Vector2d gradPos, gradVel, gradAcc;

      double step, alpha;
      double s1, s2, s3, s4, s5;
      Eigen::Matrix<double, 6, 1> beta0, beta1, beta2, beta3;
      Eigen::Vector2d outerNormal;
      int K, L;
      double violaPos, violaVel, violaAcc;
      double violaPosPenaD, violaVelPenaD, violaAccPenaD;
      double violaPosPena, violaVelPena, violaAccPena;
      double node, pena;

      const int pieceNum = T.size();
      const double integralFrac = 1.0 / integralResolution;
      for (int i = 0; i < pieceNum; i++)
      {
        const Eigen::Matrix<double, 6, 2>& c = coeffs.block<6, 2>(i * 6, 0);
        step = T(i) * integralFrac;
        for (int j = 0; j <= integralResolution; j++)
        {
          node = (j == 0 || j == integralResolution) ? 0.5 : 1.0;
          alpha = j * integralFrac;
          s1 = j * step;
          s2 = s1 * s1;
          s3 = s2 * s1;
          s4 = s2 * s2;
          s5 = s4 * s1;
          beta0(0) = 1.0, beta0(1) = s1, beta0(2) = s2, beta0(3) = s3, beta0(4) = s4, beta0(5) = s5;
          beta1(0) = 0.0, beta1(1) = 1.0, beta1(2) = 2.0 * s1, beta1(3) = 3.0 * s2, beta1(4) = 4.0 * s3, beta1(5) = 5.0
            * s4;
          beta2(0) = 0.0, beta2(1) = 0.0, beta2(2) = 2.0, beta2(3) = 6.0 * s1, beta2(4) = 12.0 * s2, beta2(5) = 20.0 *
            s3;
          beta3(0) = 0.0, beta3(1) = 0.0, beta3(2) = 0.0, beta3(3) = 6.0, beta3(4) = 24.0 * s1, beta3(5) = 60.0 * s2;
          pos = c.transpose() * beta0;
          vel = c.transpose() * beta1;
          acc = c.transpose() * beta2;
          jer = c.transpose() * beta3;

          violaVel = vel.squaredNorm() - velSqrMax;
          violaAcc = acc.squaredNorm() - accSqrMax;

          gradPos.setZero(), gradVel.setZero(), gradAcc.setZero();
          pena = 0.0;
          violaPosPena = violaVelPena = violaAccPena = 0.0;

          L = hIdx(i);
          K = hPolys[L].rows();
          for (int k = 0; k < K; k++)
          {
            outerNormal = hPolys[L].block<1, 2>(k, 0).transpose();
            violaPos = outerNormal.dot(pos) + hPolys[L](k, 2);
            if (smoothedL1(violaPos, smoothFactor, violaPosPena, violaPosPenaD))
            {
              gradPos += weightPos * violaPosPenaD * outerNormal;
              pena += weightPos * violaPosPena;
              if (term)
              {
                // 必须在半平面循环内累加：violaPosPena 每轮被下一条半平面覆盖
                term->pos += node * step * weightPos * violaPosPena;
              }
            }
          }

          // ESDF 软代价：越靠近障碍罚得越重。梯度只累加进 gradPos 与 pena，
          // 积分权重 node*step 与时间梯度由下方统一回传，此处不可再乘 dt。
          if (esdfField != nullptr)
          {
            double distEsdf = 0.0;
            double violaEsdfPena = 0.0;
            double violaEsdfPenaD = 0.0;
            Eigen::Vector2d gradDist;
            if (esdfField->query(pos.x(), pos.y(), distEsdf, gradDist) &&
                smoothedL1(dSafe - distEsdf, smoothFactor, violaEsdfPena, violaEsdfPenaD))
            {
              // 精确梯度：∂cost/∂pos = w · dpena/dviol · (−∇d)。
              // 不做正交投影、也不做幅值增强——那两步会让返回的向量不再是代价的梯度，
              // 线搜索因此找不到下降步（实测相对误差达 0.1~0.6）。
              // 若要"离墙更远"的效果，调 weightEsdf 或 dSafe，不要改梯度。
              gradPos += weightEsdf * (-violaEsdfPenaD) * gradDist;
              pena += weightEsdf * violaEsdfPena;
              if (term)
              {
                term->esdf += node * step * weightEsdf * violaEsdfPena;
              }
            }
          }

          if (smoothedL1(violaVel, smoothFactor, violaVelPena, violaVelPenaD))
          {
            gradVel += weightVel * violaVelPenaD * 2.0 * vel;
            pena += weightVel * violaVelPena;
            if (term)
            {
              // 必须在本分支内累加：未激活时 violaVelPena 不被写入
              term->vel += node * step * weightVel * violaVelPena;
            }
          }

          if (smoothedL1(violaAcc, smoothFactor, violaAccPena, violaAccPenaD))
          {
            gradAcc += weightAcc * violaAccPenaD * 2.0 * acc;
            pena += weightAcc * violaAccPena;
            if (term)
            {
              term->acc += node * step * weightAcc * violaAccPena;
            }
          }

          gradC.block<6, 2>(i * 6, 0) += (beta0 * gradPos.transpose() +
              beta1 * gradVel.transpose() +
              beta2 * gradAcc.transpose()) *
            node * step;
          gradT(i) += (gradPos.dot(vel) +
              gradVel.dot(acc) +
              gradAcc.dot(jer)) *
            alpha * node * step +
            node * integralFrac * pena;
          cost += node * step * pena;
        }
      }

      return;
    }

    static inline double costFunctional(void* ptr,
                                        const Eigen::VectorXd& x,
                                        Eigen::VectorXd& g)
    {
      Optimizer& obj = *(Optimizer*)ptr;
      const int dimTau = obj.temporalDim;
      const int dimXi = obj.spatialDim;
      const double weightT = obj.rho;
      Eigen::Map<const Eigen::VectorXd> tau(x.data(), dimTau);
      Eigen::Map<const Eigen::VectorXd> xi(x.data() + dimTau, dimXi);
      Eigen::Map<Eigen::VectorXd> gradTau(g.data(), dimTau);
      Eigen::Map<Eigen::VectorXd> gradXi(g.data() + dimTau, dimXi);

      forwardT(tau, obj.times);
      forwardP(xi, obj.vPolyIdx, obj.vPolytopes, obj.points);

      double cost;
      obj.minco.setParameters(obj.points, obj.times);
      obj.minco.getEnergy(cost);
      obj.lastEnergy = cost;
      obj.minco.getEnergyPartialGradByCoeffs(obj.partialGradByCoeffs);
      obj.minco.getEnergyPartialGradByTimes(obj.partialGradByTimes);

      obj.lastTerms = PenaltyTerms();
      attachPenaltyFunctional(obj.times, obj.minco.getCoeffs(),
                              obj.hPolyIdx, obj.hPolytopes,
                              obj.smoothEps, obj.integralRes,
                              obj.magnitudeBd, obj.penaltyWt,
                              obj.esdf.get(), obj.dSafe,
                              cost, obj.partialGradByTimes, obj.partialGradByCoeffs,
                              &obj.lastTerms);

      obj.minco.propogateGrad(obj.partialGradByCoeffs, obj.partialGradByTimes,
                              obj.gradByPoints, obj.gradByTimes);

      const double timeCost = weightT * obj.times.sum();
      obj.lastTimeCost = timeCost;
      cost += timeCost;
      obj.gradByTimes.array() += weightT;

      backwardGradT(tau, obj.gradByTimes, gradTau);
      backwardGradP(xi, obj.vPolyIdx, obj.vPolytopes, obj.gradByPoints, gradXi);
      normRetrictionLayer(xi, obj.vPolyIdx, obj.vPolytopes, cost, gradXi);

      return cost;
    }

    static inline double costDistance(void* ptr,
                                      const Eigen::VectorXd& xi,
                                      Eigen::VectorXd& gradXi)
    {
      void** dataPtrs = (void**)ptr;
      const double& dEps = *((const double*)(dataPtrs[0]));
      const Eigen::Vector2d& ini = *((const Eigen::Vector2d*)(dataPtrs[1]));
      const Eigen::Vector2d& fin = *((const Eigen::Vector2d*)(dataPtrs[2]));
      const PolyhedraV& vPolys = *((PolyhedraV*)(dataPtrs[3]));

      double cost = 0.0;
      const int overlaps = vPolys.size() / 2;

      Eigen::Matrix2Xd gradP = Eigen::Matrix2Xd::Zero(2, overlaps);
      Eigen::Vector2d a, b, d;
      Eigen::VectorXd r;
      double smoothedDistance;
      for (int i = 0, j = 0, k = 0; i <= overlaps; i++, j += k)
      {
        a = i == 0 ? ini : b;
        if (i < overlaps)
        {
          k = vPolys[2 * i + 1].cols();
          Eigen::Map<const Eigen::VectorXd> q(xi.data() + j, k);
          r = q.normalized().head(k - 1);
          b = vPolys[2 * i + 1].rightCols(k - 1) * r.cwiseProduct(r) +
            vPolys[2 * i + 1].col(0);
        }
        else
        {
          b = fin;
        }

        d = b - a;
        smoothedDistance = sqrt(d.squaredNorm() + dEps);
        cost += smoothedDistance;

        if (i < overlaps)
        {
          gradP.col(i) += d / smoothedDistance;
        }
        if (i > 0)
        {
          gradP.col(i - 1) -= d / smoothedDistance;
        }
      }

      Eigen::VectorXd unitQ;
      double sqrNormQ, invNormQ, sqrNormViolation, c, dc;
      for (int i = 0, j = 0, k; i < overlaps; i++, j += k)
      {
        k = vPolys[2 * i + 1].cols();
        Eigen::Map<const Eigen::VectorXd> q(xi.data() + j, k);
        Eigen::Map<Eigen::VectorXd> gradQ(gradXi.data() + j, k);
        sqrNormQ = q.squaredNorm();
        invNormQ = 1.0 / sqrt(sqrNormQ);
        unitQ = q * invNormQ;
        gradQ.head(k - 1) = (vPolys[2 * i + 1].rightCols(k - 1).transpose() * gradP.col(i)).array() *
          unitQ.head(k - 1).array() * 2.0;
        gradQ(k - 1) = 0.0;
        gradQ = (gradQ - unitQ * unitQ.dot(gradQ)).eval() * invNormQ;

        sqrNormViolation = sqrNormQ - 1.0;
        if (sqrNormViolation > 0.0)
        {
          c = sqrNormViolation * sqrNormViolation;
          dc = 3.0 * c;
          c *= sqrNormViolation;
          cost += c;
          gradQ += dc * 2.0 * q;
        }
      }

      return cost;
    }

    static inline void getShortestPath(const Eigen::Vector2d& ini,
                                       const Eigen::Vector2d& fin,
                                       const PolyhedraV& vPolys,
                                       const double& smoothD,
                                       Eigen::Matrix2Xd& path)
    {
      const int overlaps = vPolys.size() / 2;
      Eigen::VectorXi vSizes(overlaps);
      for (int i = 0; i < overlaps; i++)
      {
        vSizes(i) = vPolys[2 * i + 1].cols();
      }
      Eigen::VectorXd xi(vSizes.sum());
      for (int i = 0, j = 0; i < overlaps; i++)
      {
        xi.segment(j, vSizes(i)).setConstant(sqrt(1.0 / vSizes(i)));
        j += vSizes(i);
      }

      double minDistance;
      void* dataPtrs[4];
      dataPtrs[0] = (void*)(&smoothD);
      dataPtrs[1] = (void*)(&ini);
      dataPtrs[2] = (void*)(&fin);
      dataPtrs[3] = (void*)(&vPolys);
      lbfgs::lbfgs_parameter_t shortest_path_params;
      shortest_path_params.past = 3;
      shortest_path_params.delta = 1.0e-3;
      shortest_path_params.g_epsilon = 1.0e-5;

      lbfgs::lbfgs_optimize(xi,
                            minDistance,
                            &Optimizer::costDistance,
                            nullptr,
                            nullptr,
                            dataPtrs,
                            shortest_path_params);

      path.resize(2, overlaps + 2);
      path.leftCols<1>() = ini;
      path.rightCols<1>() = fin;
      Eigen::VectorXd r;
      for (int i = 0, j = 0, k; i < overlaps; i++, j += k)
      {
        k = vPolys[2 * i + 1].cols();
        Eigen::Map<const Eigen::VectorXd> q(xi.data() + j, k);
        r = q.normalized().head(k - 1);
        path.col(i + 1) = vPolys[2 * i + 1].rightCols(k - 1) * r.cwiseProduct(r) +
          vPolys[2 * i + 1].col(0);
      }

      return;
    }

    static inline bool processCorridor(const PolyhedraH& hPs,
                                       PolyhedraV& vPs)
    {
      const int sizeCorridor = hPs.size() - 1;

      vPs.clear();
      vPs.reserve(2 * sizeCorridor + 1);

      int nv;
      PolyhedronH curIH;
      PolyhedronV curIV, curIOB;
      for (int i = 0; i < sizeCorridor; i++)
      {
        if (!geo_utils::enumerateVs(hPs[i], curIV))
        {
          return false;
        }
        nv = curIV.cols();
        curIOB.resize(2, nv);
        curIOB.col(0) = curIV.col(0);
        curIOB.rightCols(nv - 1) = curIV.rightCols(nv - 1).colwise() - curIV.col(0);
        vPs.push_back(curIOB);

        curIH.resize(hPs[i].rows() + hPs[i + 1].rows(), 3);
        curIH.topRows(hPs[i].rows()) = hPs[i];
        curIH.bottomRows(hPs[i + 1].rows()) = hPs[i + 1];
        if (!geo_utils::enumerateVs(curIH, curIV))
        {
          return false;
        }
        nv = curIV.cols();
        curIOB.resize(2, nv);
        curIOB.col(0) = curIV.col(0);
        curIOB.rightCols(nv - 1) = curIV.rightCols(nv - 1).colwise() - curIV.col(0);
        vPs.push_back(curIOB);
      }

      if (!geo_utils::enumerateVs(hPs.back(), curIV))
      {
        return false;
      }
      nv = curIV.cols();
      curIOB.resize(2, nv);
      curIOB.col(0) = curIV.col(0);
      curIOB.rightCols(nv - 1) = curIV.rightCols(nv - 1).colwise() - curIV.col(0);
      vPs.push_back(curIOB);

      return true;
    }

    /**@brief 将最短路径折线转换为 MINCO 优化的初值：中间路点与时间分配
     *@param path 最短路径折线，2 x (M+1)，M 为宏段数量
     *@param speed 时间分配所用的参考速度
     *@param accLimit 加速度上限，给出每段时长的物理下限
     *@param intervalNs 每个宏段细分成的小段数量，长度为 M
     *@param innerPoints 输出的中间路点，2 x (N-1)，N 为细分后的总段数
     *@param timeAlloc 输出的每小段时长，长度为 N
     * **/
    static inline void setInitial(const Eigen::Matrix2Xd& path,
                                  const double& speed,
                                  const double& accLimit,
                                  const Eigen::VectorXi& intervalNs,
                                  Eigen::Matrix2Xd& innerPoints,
                                  Eigen::VectorXd& timeAlloc)
    {
      const int sizeM = intervalNs.size(); //宏段数量 M
      const int sizeN = intervalNs.sum(); //细分后的总段数 N，等于各宏段小段数之和
      innerPoints.resize(2, sizeN - 1); //N 段轨迹有 N-1 个中间路点，起止点由边界条件固定
      timeAlloc.resize(sizeN); //每一小段对应一个时长

      Eigen::Vector2d a, b, c; //a、b 为宏段两端点，c 为小段的步进向量
      for (int i = 0, j = 0, k = 0, l; i < sizeM; i++)
      {
        l = intervalNs(i); //当前宏段细分成 l 个小段
        a = path.col(i); //宏段起点
        b = path.col(i + 1); //宏段终点
        c = (b - a) / l; //每个小段的位移向量
        // 静止到静止的五次多项式峰值加速度约 5.7735*L/T^2，反解出满足加速度上限的最短时长；
        // 与匀速时长取较大者，避免初值时长短于物理可能值（加速度上千）把优化器逼进病态区间。
        const double segLen = c.norm();
        const double tSpeed = (speed > 0.0) ? segLen / speed : 0.0;
        const double tAcc = (accLimit > 0.0) ? std::sqrt(5.7735 * segLen / accLimit) : 0.0;
        timeAlloc.segment(j, l).setConstant(std::max(tSpeed, tAcc));
        j += l; //推进时长向量的写入位置
        for (int m = 0; m < l; m++)
        {
          if (i > 0 || m > 0) //跳过整条轨迹的起点，该点由边界条件给定，不属于优化变量
          {
            innerPoints.col(k++) = a + c * m; //沿小段等分地取出中间路点
          }
        }
      }
    }
  };
}

#endif //DX_GLOBAL_PLANNER_OPTIMIZER_HPP
