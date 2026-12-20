"""Insert the second-moment stopping test into the directional solver."""


def add_displacement_stop(edit):
    edit(
        "Eigen::Matrix3Xd ori_X = X;",
        """
        Eigen::Matrix3Xd ori_X = X;
        // Average outer product of homogeneous source coordinates.
        Eigen::Matrix4d moment = Eigen::Matrix4d::Zero();
        moment.block<3,3>(0,0) = ori_X * ori_X.transpose() / double(ori_X.cols());
        moment.block<3,1>(0,3) = ori_X.rowwise().mean();
        moment.block<1,3>(3,0) = moment.block<3,1>(0,3).transpose();
        moment(3,3) = 1.;
    """,
    )
    edit("total_iter++;", "total_iter++; count = total_iter;")
    edit(
        "double stop2 = (T.matrix() - To1).norm();",
        """
                const Eigen::Matrix4d diff = T.matrix() - To1;
                const double stop2 = diff.norm();
                const double msd = (diff * moment * diff.transpose()).trace();
                const bool stationary = step_threshold > 0. &&
                    msd <= std::pow(step_threshold * global_h, 2);
    """,
    )
    edit("if(stop2 < par.stop) break;", "if(stop2 < par.stop || stationary) break;")
