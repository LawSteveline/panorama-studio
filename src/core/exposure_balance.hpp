#pragma once
#include "core/project_types.hpp"
#include <opencv2/core.hpp>
#include <cmath>

namespace panorama {
// Common display curve for stand-alone exports and previews alongside a linear DNG.
// Input is a normalized linear sRGB channel, clipped to [0,1].
inline double displayChannel(double x, double lift) {
    const double t=x*lift/(1.+(lift-1.)*x);
    return t<=.0031308 ? 12.92*t : 1.055*std::pow(t,1./2.4)-.055;
}

std::string planExposure(std::vector<SourceImage>& sources,const std::vector<int>& connected);
void applyRawBalance(cv::Mat& samples,const RawBalance& balance,bool linear);
struct ExposureStats {
    int pairs=0;
    double before=0.,after=0.,p90=0.;
    std::uint64_t clippedAvoided=0;
};
ExposureStats balanceOverlaps(std::vector<cv::UMat>& images, std::vector<cv::UMat>& masks,
    const std::vector<cv::Point>& corners, std::vector<RawBalance>& settings,
    const std::atomic_bool& cancel);
}
