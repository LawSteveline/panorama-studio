#pragma once
#include "core/project_types.hpp"
#include <opencv2/core.hpp>
#include <tiffio.h>
#include <memory>

namespace panorama {
class LinearDng {
public:
    static void validateSize(int width, int height, int tile);
    LinearDng(const fs::path& path, int width, int height, int tile, const cv::Mat& preview);
    void write(int x, int y, const cv::Mat& bgr);
    void finish();
private:
    std::unique_ptr<TIFF,decltype(&TIFFClose)> file_{nullptr,TIFFClose};
    int tile_;
};
} // namespace panorama
