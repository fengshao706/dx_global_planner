/*
    MIT License

    Copyright (c) 2021 Zhepei Wang (wangzhepei@live.com)

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
*/

/* This is an old version of FIRI for temporary usage here. */

#ifndef FIRI_HPP
#define FIRI_HPP

#include <Eigen/Eigen>

#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <tuple>
#include <vector>
#include "utils/lbfgs.hpp"

namespace firi
{
    /**@brief 做cholesky分解，给出二阶正定矩阵A，求出一个下三角矩阵L，使得L * LT = A
     *@param A 待分解的二阶正定矩阵
     *@param L 输出的下三角矩阵L
     * **/
    inline void chol2d(const Eigen::Matrix2d &A,
                       Eigen::Matrix2d &L)
    {
        L(0, 0) = sqrt(A(0, 0));
        L(0, 1) = 0.0;
        L(1, 0) = 0.5 * (A(0, 1) + A(1, 0)) / L(0, 0);
        L(1, 1) = sqrt(A(1, 1) - L(1, 0) * L(1, 0));
        return;
    }

    /**@brief 平滑L1惩罚函数，用于将硬约束转化为可导的软约束
     *@param mu 平滑半径
     *@param x 约束违反程度
     *@param f 输出的惩罚值
     *@param df 输出的惩罚值对x的导数
     * **/
    inline bool smoothedL1(const double &mu,
                           const double &x,
                           double &f,
                           double &df)
    {
        if (x < 0.0) //没有违反约束就直接返回
        {
            return false;
        }
        else if (x > mu) //超出约束很多的时候直接减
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

    /**@brief 给定椭球的参数和约束平面的参数，计算达到目标函数的代价以及梯度
     *@param data 约束参数
     *@param x 椭球L矩阵参数
     *@param grad 输出的梯度
     * **/
    inline double costMVIE(void *data,
                           const Eigen::VectorXd &x,
                           Eigen::VectorXd &grad)
    {
        //做成连续内存地址
        const int64_t *pM = (int64_t *)data; //凸多面体的约束平面数量
        const double *pSmoothEps = (double *)(pM + 1); //平滑L1的平滑半径
        const double *pPenaltyWt = pSmoothEps + 1; //约束惩罚权重
        const double *pA = pPenaltyWt + 1; //所有约束平面的法向量

        const int M = *pM; //约束的平面数量
        const double smoothEps = *pSmoothEps;
        const double penaltyWt = *pPenaltyWt;
        Eigen::Map<const Eigen::MatrixX2d> A(pA, M, 2); //约束平面的法向量组成的矩阵
        Eigen::Map<const Eigen::Vector2d> p(x.data()); //需要优化的变量
        Eigen::Map<const Eigen::Vector2d> rtd(x.data() + 2); //L矩阵的两个对角线元素
        const double cde = x(4); //L矩阵的下三角矩阵的非对角元素
        Eigen::Map<Eigen::Vector2d> gdp(grad.data()); //目标函数对优化变量x的梯度
        Eigen::Map<Eigen::Vector2d> gdrtd(grad.data() + 2); //目标函数对于L矩阵对角线元素的梯度
        double &gdcde = grad(4); //目标函数对于L矩阵下三角元素的梯度

        double cost = 0;
        gdp.setZero();
        gdrtd.setZero();
        gdcde = 0.0;

        Eigen::Matrix2d L;
        L(0, 0) = rtd(0) * rtd(0) + DBL_EPSILON;
        L(0, 1) = 0.0;
        L(1, 0) = cde;
        L(1, 1) = rtd(1) * rtd(1) + DBL_EPSILON;  //填充L矩阵

        const Eigen::MatrixX2d AL = A * L; //将椭球L矩阵在每一个约束平面法向量上进行变换
        const Eigen::VectorXd normAL = AL.rowwise().norm(); //计算AL每一行的长度。即椭球沿着第n个平面的法向量方向所能延伸的距离
        const Eigen::Matrix2Xd adjNormAL = (AL.array().colwise() / normAL.array()).transpose(); //将AL的每一行单位化
        const Eigen::VectorXd consViola = (normAL + A * p).array() - 1.0; //约束违反量，约束为椭球的边缘不能超出多面体的面

        double c, dc;
        Eigen::Vector2d vec;
        for (int i = 0; i < M; ++i)
        {
            if (smoothedL1(smoothEps, consViola(i), c, dc))
            {
                cost += c;
                vec = dc * A.row(i).transpose();
                gdp += vec;
                gdrtd += adjNormAL.col(i).cwiseProduct(vec);
                gdcde += adjNormAL(0, i) * vec(1);
            }
        }
        cost *= penaltyWt;
        gdp *= penaltyWt;
        gdrtd *= penaltyWt;
        gdcde *= penaltyWt;

        cost -= log(L(0, 0)) + log(L(1, 1));
        gdrtd(0) -= 1.0 / L(0, 0);
        gdrtd(1) -= 1.0 / L(1, 1);

        gdrtd(0) *= 2.0 * rtd(0);
        gdrtd(1) *= 2.0 * rtd(1);

        return cost;
    }

    // Each row of hPoly is defined by h0, h1, h2, h3 as
    // h0*x + h1*y + h2*z + h3 <= 0
    // R, p, r are ALWAYS taken as the initial guess
    // R is also assumed to be a rotation matrix
    /**@brief 在一个凸多面体内部，找一个体积最大的椭球
     *@param hPoly 约束面
     *@param R 输入输出的椭球旋转矩阵
     *@param p 输入输出的椭球中心坐标
     *@param r 输入输出的椭球三轴轴长
     *@return 求解是否成功
     * **/
    inline bool maxVolInsEllipsoid(const Eigen::MatrixX3d &hPoly,
                                   Eigen::Matrix2d &R,
                                   Eigen::Vector2d &p,
                                   Eigen::Vector2d &r)
    {
        // Find the deepest interior point
        const int M = hPoly.rows();
        Eigen::MatrixX3d Alp(M, 3); //线性规划约束矩阵
        Eigen::VectorXd blp(M); //每一个平面的右端常数项
        Eigen::Vector3d clp, xlp; //线性规划的目标函数系数向量
        const Eigen::ArrayXd hNorm = hPoly.leftCols<2>().rowwise().norm(); //计算约束平面的向量模长
        int badRows = 0;
        for (int i = 0; i < M; ++i)
        {
            if (!hPoly.row(i).allFinite() || !(hNorm(i) > 0.0))
            {
                ++badRows;
            }
        }
        if (badRows > 0)
        {
            return false;
        }
        Alp.leftCols<2>() = hPoly.leftCols<2>().array().colwise() / hNorm; //化为单位向量
        Alp.rightCols<1>().setConstant(1.0); //将第四个值设为常数1.0
        blp = -hPoly.rightCols<1>().array() / hNorm;
        clp.setZero();
        clp(2) = -1.0;
        const double maxdepth = -sdlp::linprog<3>(clp, Alp, blp, xlp); //正式求解线性规划问题
        if (!(maxdepth > 0.0) || std::isinf(maxdepth)) //求解失败
        {
            return false;
        }
        const Eigen::Vector2d interior = xlp.head<2>(); //获取前面求解出来的线性规划问题的x,y,z值，作为圆的初始圆心

        // Prepare the data for MVIE optimization
        uint8_t *optData = new uint8_t[sizeof(int64_t) + (2 + 2 * M) * sizeof(double)];
        int64_t *pM = (int64_t *)optData;
        double *pSmoothEps = (double *)(pM + 1);
        double *pPenaltyWt = pSmoothEps + 1;
        double *pA = pPenaltyWt + 1;

        *pM = M; //将凸多面体的数量写入连续内存pM中
        Eigen::Map<Eigen::MatrixX2d> A(pA, M, 2);
        A = Alp.leftCols<2>().array().colwise() /
            (blp - Alp.leftCols<2>() * interior).array();  //将每条约束两边同时各自除以最深内点到墙面的距离，让约束右端统一变成 1

        Eigen::VectorXd x(5);
        const Eigen::Matrix2d Q = R * (r.cwiseProduct(r)).asDiagonal() * R.transpose();
        Eigen::Matrix2d L;
        chol2d(Q, L);

        x.head<2>() = p - interior; //椭球中心（相对 interior 的偏移）
        x(2) = sqrt(L(0, 0)); //L 对角元 0 的平方根
        x(3) = sqrt(L(1, 1)); //L 对角元 1 的平方根
        x(4) = L(1, 0); //剪切量：决定主轴方向与长宽比

        double minCost;
        lbfgs::lbfgs_parameter_t paramsMVIE;
        paramsMVIE.mem_size = 18;
        paramsMVIE.g_epsilon = 0.0;
        paramsMVIE.min_step = 1.0e-32;
        paramsMVIE.past = 3;
        paramsMVIE.delta = 1.0e-5;
        paramsMVIE.max_iterations = 100;
        *pSmoothEps = 1.0e-2;
        *pPenaltyWt = 1.0e+3;

        int ret = lbfgs::lbfgs_optimize(x,
                                        minCost,
                                        &costMVIE,
                                        nullptr,
                                        nullptr,
                                        optData,
                                        paramsMVIE);

        // if (ret < 0)
        // {
        //     printf("FIRI WARNING: %s\n", lbfgs::lbfgs_strerror(ret));
        // }

        p = x.head<2>() + interior;
        L(0, 0) = x(2) * x(2);
        L(0, 1) = 0.0;
        L(1, 0) = x(4);
        L(1, 1) = x(3) * x(3);
        Eigen::JacobiSVD<Eigen::Matrix2d, Eigen::FullPivHouseholderQRPreconditioner> svd(L, Eigen::ComputeFullU);
        const Eigen::Matrix2d U = svd.matrixU();
        const Eigen::Vector2d S = svd.singularValues();
        if (U.determinant() < 0.0)
        {
            R.col(0) = U.col(1);
            R.col(1) = U.col(0);
            r(0) = S(1);
            r(1) = S(0);
        }
        else
        {
            R = U;
            r = S;
        }

        delete[] optData;

        return ret >= 0;
    }

    /**@brief 给定种子线段和障碍物点，膨胀出一个凸多面体
     *@param bd 四条线构成的包围盒
     *@param pc 障碍物点集
     *@param a 种子线段起点
     *@param b 种子线段终点
     *@param hPoly 输出的膨胀出的凸多面体
     *@param iterations 迭代轮数
     *@param epsilon 容差
     * **/
    inline bool firi(const Eigen::MatrixX3d &bd,
                     const Eigen::Matrix2Xd &pc,
                     const Eigen::Vector2d &a,
                     const Eigen::Vector2d &b,
                     Eigen::MatrixX3d &hPoly,
                     const int iterations = 4,
                     const double epsilon = 1.0e-6)
    {
        const Eigen::Vector3d ah(a(0), a(1), 1.0);
        const Eigen::Vector3d bh(b(0), b(1), 1.0);

        if ((bd * ah).maxCoeff() > 0.0 ||
            (bd * bh).maxCoeff() > 0.0) //端点在包围盒之外
        {
            return false;
        }

        const int M = bd.rows(); //包围盒面数
        const int N = pc.cols(); //障碍物点数，每列一个点

        Eigen::Matrix2d R = Eigen::Matrix2d::Identity(); //椭圆的两个主轴方向
        Eigen::Vector2d p = 0.5 * (a + b); //种子线段的中点
        Eigen::Vector2d r = Eigen::Vector2d::Ones(); //坐标系非均匀缩放
        Eigen::MatrixX3d forwardH(M + N, 3);
        int nH = 0;

        for (int loop = 0; loop < iterations; ++loop)
        {
            //世界→归一化坐标系的线性部分（不含平移）：Rᵀ 旋转到内切椭圆主轴，diag(1/r) 按半轴长缩放把椭圆压成单位圆
            const Eigen::Matrix2d forward = r.cwiseInverse().asDiagonal() * R.transpose();
            //forward 的逆（R·diag(r)），用于变换半平面法向量：法向量按逆变换的转置走，故是行向量右乘
            const Eigen::Matrix2d backward = R * r.asDiagonal();
            //bd 的 M 条边的法向量搬到归一化系，也就是统一坐标系
            const Eigen::MatrixX2d forwardB = bd.leftCols<2>() * backward;
            //bd 的 M 条边的偏移项搬到归一化系：dᵢ → nᵢ·p + dᵢ
            const Eigen::VectorXd forwardD = bd.rightCols<1>() + bd.leftCols<2>() * p;
            //全部障碍点搬到归一化系（先平移 −p 再 forward），共 N 列
            const Eigen::Matrix2Xd forwardPC = forward * (pc.colwise() - p);
            //种子线段起点 a 搬到归一化系
            const Eigen::Vector2d fwd_a = forward * (a - p);
            //种子线段终点 b 搬到归一化系
            const Eigen::Vector2d fwd_b = forward * (b - p);

            const Eigen::VectorXd distDs = forwardD.cwiseAbs().cwiseQuotient(forwardB.rowwise().norm()); //在归一化坐标系里，原点到盒子第i条边的距离
            //障碍侧：N 条切线半平面
            Eigen::MatrixX3d tangents(N, 3);
            //障碍侧的排序键：第 i 条切线到原点的距离（归一化坐标系下的长度，无量纲）
            Eigen::VectorXd distRs(N);

            for (int i = 0; i < N; i++)
            {
                distRs(i) = forwardPC.col(i).norm();
                tangents(i, 2) = -distRs(i);
                tangents.block<1, 2>(i, 0) = forwardPC.col(i).transpose() / distRs(i);
                if (tangents.block<1, 2>(i, 0).dot(fwd_a) + tangents(i, 2) > epsilon) //种子线段的起点在当前切线外侧的情况
                {//使用过障碍点和线段起点的直线代替
                    const Eigen::Vector2d delta = forwardPC.col(i) - fwd_a; //障碍点和种子线段起点的坐标差值
                    tangents.block<1, 2>(i, 0) = fwd_a - (delta.dot(fwd_a) / delta.squaredNorm()) * delta; //计算过障碍物点和线段起点的直线的法向量
                    distRs(i) = tangents.block<1, 2>(i, 0).norm();
                    tangents(i, 2) = -distRs(i);
                    tangents.block<1, 2>(i, 0) /= distRs(i);
                }
                if (tangents.block<1, 2>(i, 0).dot(fwd_b) + tangents(i, 2) > epsilon) //种子线段的终点在当前切线外侧的情况
                {//使用过障碍点和线段终点的直线代替
                    const Eigen::Vector2d delta = forwardPC.col(i) - fwd_b;
                    tangents.block<1, 2>(i, 0) = fwd_b - (delta.dot(fwd_b) / delta.squaredNorm()) * delta;
                    distRs(i) = tangents.block<1, 2>(i, 0).norm();
                    tangents(i, 2) = -distRs(i);
                    tangents.block<1, 2>(i, 0) /= distRs(i);
                }
                if (tangents.block<1, 2>(i, 0).dot(fwd_a) + tangents(i, 2) > epsilon) //当无法找出合理的线段时，改用过种子线段自身的AB端点作为直线
                {
                    //二维下退化为"过种子线段 AB 的直线"：法向量取其垂直方向（三维的叉积在二维不存在）
                    const Eigen::Vector2d dir = fwd_b - fwd_a;
                    Eigen::Vector2d n(-dir.y(), dir.x());
                    n.normalize();
                    tangents.block<1, 2>(i, 0) = n.transpose();
                    tangents(i, 2) = -n.dot(fwd_a);
                    tangents.row(i) *= tangents(i, 2) > 0.0 ? -1.0 : 1.0;
                }
            }

            Eigen::Matrix<uint8_t, -1, 1> bdFlags = Eigen::Matrix<uint8_t, -1, 1>::Constant(M, 1); //盒子的M条边候选是否被使用
            Eigen::Matrix<uint8_t, -1, 1> pcFlags = Eigen::Matrix<uint8_t, -1, 1>::Constant(N, 1); //N条障碍物切线候选是否被使用

            nH = 0;

            //贪心循环的终止旗标：true 表示所有候选约束都已收进 forwardH 或已排除（每轮末尾会重算）
            bool completed = false;
            //"当前赢家"的下标：盒边、障碍切线。bdMinId 由下一行直接写入，pcMinId 由后面的 minCoeff 写入
            int bdMinId = 0, pcMinId = 0;
            //盒边里离原点最近的那条的距离，同时把它的下标写回 bdMinId
            double minSqrD = distDs.minCoeff(&bdMinId);
            //障碍切线侧的最小距离，先置 +∞ 占位：N=0（附近无障碍点）时不调 minCoeff，保持 +∞ 使其永不被选中
            double minSqrR = INFINITY;
            if (distRs.size() != 0)
            {
                minSqrR = distRs.minCoeff(&pcMinId); //寻找障碍切线到坐标原点的最小距离
            }
            for (int i = 0; !completed && i < (M + N); ++i)
            {
                if (minSqrD < minSqrR) //盒边最近线比障碍物切线最近线更近的情况，将盒边收入
                {
                    forwardH.block<1, 2>(nH, 0) = forwardB.row(bdMinId);
                    forwardH(nH, 2) = forwardD(bdMinId);
                    bdFlags(bdMinId) = 0;
                }
                else //切线更近，将切线收入forwardH
                {
                    forwardH.row(nH) = tangents.row(pcMinId);
                    pcFlags(pcMinId) = 0;
                }

                completed = true;
                minSqrD = INFINITY;
                for (int j = 0; j < M; ++j)
                {
                    if (bdFlags(j)) //盒子的第M条边候选没有被使用的情况
                    {
                        completed = false;
                        if (minSqrD > distDs(j)) //贪心寻找最近盒边
                        {
                            bdMinId = j;
                            minSqrD = distDs(j);
                        }
                    }
                }
                minSqrR = INFINITY;
                for (int j = 0; j < N; ++j)
                {
                    if (pcFlags(j)) //障碍物点未被使用的情况
                    {
                        if (forwardH.block<1, 2>(nH, 0).dot(forwardPC.col(j)) + forwardH(nH, 2) > -epsilon) //点在新约束边界上或者外侧
                        {
                            pcFlags(j) = 0;
                        }
                        else
                        {
                            completed = false;
                            if (minSqrR > distRs(j))
                            {
                                pcMinId = j;
                                minSqrR = distRs(j);
                            }
                        }
                    }
                }
                ++nH;
            }

            hPoly.resize(nH, 3);
            for (int i = 0; i < nH; ++i)
            {
                hPoly.block<1, 2>(i, 0) = forwardH.block<1, 2>(i, 0) * forward;
                hPoly(i, 2) = forwardH(i, 2) - hPoly.block<1, 2>(i, 0).dot(p);
            }

            if (loop == iterations - 1)
            {
                break;
            }

            maxVolInsEllipsoid(hPoly, R, p, r);
        }

        return true;
    }

}

#endif
