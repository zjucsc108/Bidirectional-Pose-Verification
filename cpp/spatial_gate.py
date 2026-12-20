"""Generate BPV.h from the pinned FR-ICP header, leaving that file untouched."""

from pathlib import Path
import sys

from displacement_stop import add_displacement_stop


def generate(source):
    # Restrict every replacement to the point-to-plane Gauss-Newton overload.
    signature = "    void point_to_plane_GN("
    prefix, body = source.split(signature)

    def edit(old, new, expected=1):
        nonlocal body
        if body.count(old) != expected:
            raise ValueError(f"Unexpected FR-ICP header at {old!r}. Use the bundled version.")
        body = body.replace(old, new)

    prefix += """
    // BPV settings for one directional fit. Zero disables the respective test.
    double gate = 0.;
    double step_threshold = 0.;
    int count = 0;
"""
    edit(
        "KDtree kdtree(Y);",
        """
        KDtree kdtree(Y);
        Eigen::VectorXd radius(Y.cols());
        Eigen::VectorXd support = Eigen::VectorXd::Ones(X.cols());
        for (int j = 0; j < Y.cols(); ++j) {
            int ids[7];
            double distances[7];
            kdtree.query(Y.col(j).data(), 7, ids, distances);
            // The first neighbor is the point itself. Distances are squared.
            radius(j) = std::sqrt(.5 * (distances[3] + distances[4]));
        }
        double global_h;
        igl::median(radius, global_h);
        const double cutoff = std::max(2.e-12, gate * global_h);
        auto accepted = [&](int i, int id) {
            return gate == 0. || (X.col(i) - Y.col(id)).norm() < cutoff;
        };
        auto merit = [&](Eigen::VectorXd& residual, double nu) {
            if (gate == 0.) return get_energy(par.f, residual, nu);
            double energy = 0.;
            for (int i = 0; i < residual.size(); ++i)
                energy += 1. - support[i] * std::exp(-.5 * residual[i] * residual[i] / (nu * nu));
            return energy;
        };
    """,
    )

    # Recompute support for the initial, fallback and accelerated candidates.
    # When an accelerated pose is restored, its mask must be restored with it.
    edit("Qp.col(i) = Y.col(id);", "support[i] = accepted(i, id); Qp.col(i) = Y.col(id);", 3)
    edit("get_energy(par.f, W, nu1)", "merit(W, nu1)", 3)
    edit("Eigen::VectorXd lowest_W = W;", "Eigen::VectorXd lowest_W = W, lowest_support = support;")
    edit("W = lowest_W;", "W = lowest_W; support = lowest_support;")
    edit(
        "robust_weight(par.f, W, nu1);",
        """
                robust_weight(par.f, W, nu1);
                // The ungated control uses the original FR-ICP weight update.
                // Only the gated solver can lose all matches to the spatial mask.
                if (gate > 0.) {
                    W.array() *= support.array();
                    if (W.sum() < 1.e-10) {
                        par.res_trans = T.matrix();
                        return;
                    }
                }
    """,
    )
    # A perfectly planar patch can have zero projected neighbor variation.
    edit(
        "nu1 = nu1>nu2? nu1:nu2;",
        """
            nu2 = std::max(nu2, std::numeric_limits<double>::epsilon());
            nu1 = std::max(nu1, nu2);
    """,
    )
    add_displacement_stop(edit)
    return prefix + signature + body


if __name__ == "__main__":
    src, dest = map(Path, sys.argv[1:])
    dest.write_text(generate(src.read_text(encoding="utf-8")), encoding="utf-8")
