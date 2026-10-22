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

#ifndef SFC_GEN_HPP
#define SFC_GEN_HPP

#include "geo_utils.hpp"
#include "firi.hpp"
#include <deque>
#include <memory>
#include <Eigen/Eigen>

namespace sfc_gen
{
    /**@brief 生成安全走廊所需的凸多边形集合
     *@param path 路径点坐标集合，该坐标相对于世界坐标系
     *@param points 障碍物表面点的集合
     *@param lowCorner 世界地图的最小角
     *@param highCorner 世界地图的最大角
     *@param progress 沿路径每次前进的步长
     *@param range 初始化包围盒的半边长
     *@param hlines 输出的直线方程集合
     *@param eps 可容忍的点到凸多边形的距离
     * **/
    inline void convexCover(const std::vector<Eigen::Vector2d> &path,
                            const std::vector<Eigen::Vector2d> &points,
                            const Eigen::Vector2d &lowCorner,
                            const Eigen::Vector2d &highCorner,
                            const double &progress,
                            const double &range,
                            std::vector<Eigen::MatrixX3d> &hlines,
                            const double eps = 1.0e-6)
    {
        hlines.clear();
        const int n = path.size();
        Eigen::Matrix<double, 4, 3> bd = Eigen::Matrix<double, 4, 3>::Zero(); //矩形有四条边，故设为4行，直线方程有三个参数，故设为三列
        bd(0, 0) = 1.0;
        bd(1, 1) = 1.0;
        bd(2, 1) = -1.0;
        bd(3, 0) = -1.0; //初始化各边的法向量

        Eigen::MatrixX3d hp, gap; //凸多边形
        Eigen::Vector2d a, b = path[0]; //用于表示当前处理的一小段路径
        std::vector<Eigen::Vector2d> valid_pc; //长方形内的障碍点
        std::vector<Eigen::Vector2d> bs; //路径上的分段点
        valid_pc.reserve(points.size());
        for (int i = 1; i < n;) //遍历路径上的所有点
        {
            a = b;
            if ((a - path[i]).norm() > progress)
            {
                b = (path[i] - a).normalized() * progress + a; //单位向量乘上步长加上原本的a坐标得到向路径点走一段距离后的b坐标
            }
            else
            {
                b = path[i];
                i++;
            }
            bs.emplace_back(b);

            //初始化平面方程中的c项，顺序与法向量一致：+x、+y、-y、-x
            bd(0, 2) = -std::min(std::max(a(0), b(0)) + range, highCorner(0)); //x上界
            bd(1, 2) = -std::min(std::max(a(1), b(1)) + range, highCorner(1)); //y上界
            bd(2, 2) = +std::max(std::min(a(1), b(1)) - range, lowCorner(1));  //y下界
            bd(3, 2) = +std::max(std::min(a(0), b(0)) - range, lowCorner(0));  //x下界

            valid_pc.clear();
            for (const Eigen::Vector2d &p : points) //遍历障碍物表面点
            {
                if ((bd.leftCols<2>() * p + bd.rightCols<1>()).maxCoeff() < 0.0) //AP+D<0，满足约束，即点在矩形内
                {
                    valid_pc.emplace_back(p);
                }
            }

            if (valid_pc.empty())
            {
                //盒内没有障碍点：bd 本身就是合法的安全凸多边形，直接采用（也避免 valid_pc[0] 越界）
                hlines.emplace_back(bd);
                continue;
            }

            Eigen::Map<const Eigen::Matrix<double, 2, -1, Eigen::ColMajor>> pc(valid_pc[0].data(), 2, valid_pc.size()); //适配firi接口要求，零拷贝转换成2 x N的矩阵，每一列代表一个障碍点

            firi::firi(bd, pc, a, b, hp, 10); //运行firi算法，hp即为生成的当前路径段对应的安全凸多边形
            const Eigen::ArrayXd hpNorm = hp.leftCols<2>().rowwise().norm(); //半平面法向归一化，使 eps 具有真实几何距离的量纲
            hp.array().colwise() /= hpNorm;

            if (hlines.size() != 0)
            {
                const Eigen::Vector3d ah(a(0), a(1), 1.0);
                if (2 <= ((hp * ah).array() > -eps).cast<int>().sum() +
                             ((hlines.back() * ah).array() > -eps).cast<int>().sum()) //此时点a在角点附近，即当前路径连接点已经退化到两个凸多边形的角落附近
                {
                    firi::firi(bd, pc, a, a, gap, 1); //围绕连接点a，单独生成一个小凸区域
                    const Eigen::ArrayXd gapNorm = gap.leftCols<2>().rowwise().norm();
                    gap.array().colwise() /= gapNorm;
                    hlines.emplace_back(gap);
                }
            }

            hlines.emplace_back(hp);
        }
    }

    /**@brief 运行剪枝算法，去除重叠的凸多边形
     *@param hpolys 待处理的凸多边形集合，以及作为输出的凸多边形集合
     * **/
    inline void shortCut(std::vector<Eigen::MatrixX3d> &hpolys)
    {
        std::vector<Eigen::MatrixX3d> htemp = hpolys;
        if (htemp.size() == 1)
        {
            Eigen::MatrixX3d headPoly = htemp.front();
            htemp.insert(htemp.begin(), headPoly);
        }
        hpolys.clear();

        int M = htemp.size();
        bool overlap;
        std::deque<int> idices;
        idices.push_front(M - 1);
        for (int i = M - 1; i >= 0; i--) //倒着搜索，也就是从最后一个poly开始搜索
        {
            for (int j = 0; j < i; j++) //正着搜索，也就是从头开始寻找看看是否有区域联通
            {
                if (j < i - 1)
                {
                    overlap = geo_utils::overlap(htemp[i], htemp[j], 0.01); //判断多面体是否有交集
                }
                else //相邻两个凸多边形必然联通
                {
                    overlap = true;
                }
                if (overlap)
                {
                    idices.push_front(j); //将下标加入
                    i = j + 1; //去掉原本i和j中间的部分
                    break;
                }
            }
        }
        for (const auto &ele : idices)
        {
            hpolys.push_back(htemp[ele]);
        }
    }

}

#endif
