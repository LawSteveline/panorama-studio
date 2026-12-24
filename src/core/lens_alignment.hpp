#pragma once
#include "core/project_types.hpp"
#include <opencv2/core.hpp>

namespace panorama {
struct LensAlignment {
    std::vector<int> indices;
    std::vector<cv::Mat> rotations;
    std::vector<cv::Mat> offsets;
    double before = 0;
    double focal = 0;
    double radial = 0;
    double medianError = 0;
    double p90Error = 0;
    int controls = 0;
};

LensAlignment alignLens(const std::vector<cv::Mat>& frames, double initialFocal,
                        const ProgressCallback& progress, std::atomic_bool& cancel);
}
