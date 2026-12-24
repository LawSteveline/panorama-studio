#pragma once

#include "core/project_types.hpp"

#include <opencv2/core.hpp>

namespace panorama {

class RawDecoder {
public:
    static bool supports(const fs::path& path);
    static bool isRaw(const fs::path& path);
    static SourceImage inspect(const fs::path& path, bool isDetail, int originalIndex);
    static cv::Mat loadPreview(const fs::path& path, int maxEdge);
    static cv::Mat decodeFull(const fs::path& path, bool linear = false);

private:
    static cv::Mat decodeRawFull(const fs::path& path, bool halfSize = false, bool linear = false);
};

} // namespace panorama
