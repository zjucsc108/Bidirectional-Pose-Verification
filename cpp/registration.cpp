// CPU interface to the point-to-plane solver generated from FR-ICP.
// Input buffers are row-major NumPy arrays. Each XYZ row is an Eigen column.
#include <cmath>
#include <iostream>
#include <omp.h>

#include "BPV.h"

namespace {
struct SingleThread {
    int previous = omp_get_max_threads();
    SingleThread() { omp_set_num_threads(1); }
    ~SingleThread() { omp_set_num_threads(previous); }
};
}  // namespace

extern "C" int bpv_fit(int nx, int ny, const double* source, const double* target,
                       const double* src_normals, const double* tgt_normals,
                       double gate, double tolerance, double begin_k, double end_k,
                       double* transform, int* iterations) {
    try {
        SingleThread scope;
        using Points = Eigen::Matrix3Xd;
        Points x = Eigen::Map<const Points>(source, 3, nx);
        Points y = Eigen::Map<const Points>(target, 3, ny);
        Points xn = Eigen::Map<const Points>(src_normals, 3, nx);
        Points yn = Eigen::Map<const Points>(tgt_normals, 3, ny);

        // Normalize by a common bounding-box diagonal. Centering each view
        // independently would change the physical starting pose.
        const double scale = std::max(
            (x.rowwise().maxCoeff() - x.rowwise().minCoeff()).norm(),
            (y.rowwise().maxCoeff() - y.rowwise().minCoeff()).norm());
        if (!(scale > 0.0) || !std::isfinite(scale)) return 1;
        x /= scale;
        y /= scale;
        Eigen::Vector3d xm = Eigen::Vector3d::Zero();
        Eigen::Vector3d ym = Eigen::Vector3d::Zero();

        ICP::Parameters p;
        p.use_init = true;
        p.init_trans = Eigen::Matrix4d::Identity();
        p.f = ICP::WELSCH;
        p.use_AA = true;
        p.nu_begin_k = begin_k;
        p.nu_end_k = end_k;

        FRICP<3> solver;
        solver.gate = gate;
        solver.step_threshold = tolerance;
        solver.point_to_plane_GN(x, y, xn, yn, xm, ym, p);
        *iterations = solver.count;
        p.res_trans.block(0, 3, 3, 1) *= scale;
        Eigen::Map<Eigen::Matrix<double, 4, 4, Eigen::RowMajor>> output(transform);
        output = p.res_trans;
        return output.allFinite() ? 0 : 2;
    } catch (...) {
        // Never propagate a C++ exception across the ctypes boundary.
        return 3;
    }
}
