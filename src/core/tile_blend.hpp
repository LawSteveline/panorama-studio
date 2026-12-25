#pragma once
#include "core/project_types.hpp"
#include <opencv2/core.hpp>

namespace panorama {
// Four pyramid reductions have a combined analysis/synthesis support of 60 px.
// Keep origins aligned to 16 so adjacent tiles use the same sampling phase.
constexpr int kLevels = 4;
constexpr int kHalo = 4 * (1 << kLevels);
struct TileStatistics {
    std::uint64_t detailPixels = 0;
    std::uint64_t basePixels = 0;
    std::uint64_t uncoveredPixels = 0;
};

struct Contribution {
    fs::path path;
    bool detail = false;
    int localX = 0;
    int localY = 0;
};

cv::Mat compositeTile(const std::vector<Contribution>& contributions, int width, int height,
                      TileStatistics& statistics, cv::Mat* view = nullptr, cv::Mat* linear = nullptr,
                      double displayLift = 1.);
} // namespace panorama
