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

#ifndef GEO_UTILS_HPP
#define GEO_UTILS_HPP

#include "../utils/sdlp.hpp"

#include <Eigen/Eigen>

#include <cmath>

namespace geo_utils
{
    // hPoly 每行是一条边：[h0, h1, h2]，含义 h0*x + h1*y + h2 <= 0
    inline bool overlap(const Eigen::MatrixX3d &hPoly0,
                        const Eigen::MatrixX3d &hPoly1,
                        const double eps = 1.0e-6)
    {
        const int m = hPoly0.rows();
        const int n = hPoly1.rows();
        Eigen::MatrixX3d A(m + n, 3);
        Eigen::Vector3d c, x;
        Eigen::VectorXd b(m + n);
        A.leftCols<2>().topRows(m) = hPoly0.leftCols<2>();
        A.leftCols<2>().bottomRows(n) = hPoly1.leftCols<2>();
        A.rightCols<1>().setConstant(1.0);
        b.topRows(m) = -hPoly0.rightCols<1>();
        b.bottomRows(n) = -hPoly1.rightCols<1>();
        c.setZero();
        c(2) = -1.0;

        const double minmaxsd = sdlp::linprog<3>(c, A, b, x);

        return minmaxsd < -eps && !std::isinf(minmaxsd);
    }

    // 求凸多边形的全部顶点。hPoly 每行是一条半平面 [a_x, a_y, d]，
    // 含义 a_x*x + a_y*y + d <= 0；要求 hPoly 描述有界凸多边形且法向已归一化。
    // vPoly 输出 2 x nv，每列一个顶点，顺序不作保证（forwardP 只做凸组合，与顺序无关）。
    // 返回 false 表示无法得到合法多边形（约束少于 3 条，或顶点少于 3 个）。
    // epsilon 兼作平行判定、可行性容差与去重阈值，单位为米（该语义依赖法向归一化）。
    inline bool enumerateVs(const Eigen::MatrixX3d &hPoly,
                            Eigen::Matrix2Xd &vPoly,
                            const double epsilon = 1.0e-6)
    {
        const int m = hPoly.rows();
        if (m < 3)
        {
            // 有界平面多边形至少由 3 条半平面围成，少于 3 条必然无界
            return false;
        }

        // C(m,2) 是候选顶点的数量上界：每个顶点必是某两条边界的交点
        Eigen::Matrix2Xd cand(2, m * (m - 1) / 2);
        int num = 0;
        for (int i = 0; i < m; i++)
        {
            for (int j = i + 1; j < m; j++)
            {
                // 取两条边界的法向；block<1,2> 是行向量，转置成列向量使用
                const Eigen::Vector2d ni = hPoly.block<1, 2>(i, 0).transpose();
                const Eigen::Vector2d nj = hPoly.block<1, 2>(j, 0).transpose();
                // 2x2 系数行列式，即两法向的叉积；接近 0 表示两边界平行，无唯一交点
                const double det = ni(0) * nj(1) - ni(1) * nj(0);
                if (std::fabs(det) <= epsilon)
                {
                    continue;
                }
                // Cramer 法则解 ni·p = -d_i 与 nj·p = -d_j
                const Eigen::Vector2d p((-hPoly(i, 2) * nj(1) + hPoly(j, 2) * ni(1)) / det,
                                        (-hPoly(j, 2) * ni(0) + hPoly(i, 2) * nj(0)) / det);
                // 交点必须同时满足全部 m 条半平面，否则只是两条边界延长线的交点
                if ((hPoly.leftCols<2>() * p + hPoly.rightCols<1>()).maxCoeff() > epsilon)
                {
                    continue;
                }
                cand.col(num++) = p;
            }
        }

        // O(num^2) 去重：三条以上边界共点时，同一顶点会被多个点对重复算出
        Eigen::Matrix2Xd uniq(2, num);
        int keep = 0;
        for (int i = 0; i < num; i++)
        {
            bool dup = false;
            for (int j = 0; j < keep; j++)
            {
                if ((cand.col(i) - uniq.col(j)).norm() <= epsilon)
                {
                    dup = true;
                    break;
                }
            }
            if (!dup)
            {
                // 保留首次算出的原始交点，不做平均，也不投影回边界修正
                uniq.col(keep) = cand.col(i);
                keep++;
            }
        }

        // 有界多边形至少有 3 个顶点；不足说明输入退化成线段，或约束自相矛盾
        if (keep < 3)
        {
            return false;
        }
        // 仅在成功时写回，失败时不动调用方的 vPoly
        vPoly = uniq.leftCols(keep);
        return true;
    }


} // namespace geo_utils

#endif
