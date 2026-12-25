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
    static cv::Mat decodeFull(const SourceImage& source, bool linear = false);
    static cv::Mat meteringPreview(const SourceImage& source);

private:
    static cv::Mat decodeRawFull(const fs::path& path, bool halfSize, bool linear = false, const RawBalance* balance = nullptr);
};

} // namespace panorama
