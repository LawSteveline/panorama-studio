#include "core/raw_decoder.hpp"
#include "core/exposure_balance.hpp"

#include <libraw/libraw.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <set>

namespace panorama {
namespace {

std::string lowerExtension(const fs::path& path) {
    std::string extension = path.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(), [](const unsigned char character) {
        return static_cast<char>(std::tolower(character));
    });
    return extension;
}

const std::set<std::string> kRawExtensions{
    ".3fr", ".arw", ".cr2", ".cr3", ".dng", ".erf", ".kdc", ".mrw", ".nef", ".nrw",
    ".orf", ".pef", ".raf", ".raw", ".rw2", ".sr2", ".srf", ".x3f",
};

std::string utf8Path(const fs::path& path) {
    return path.string();
}

[[noreturn]] void throwLibRawError(const fs::path& path, const int errorCode) {
    throw EngineError("RAW-Datei konnte nicht gelesen werden: " + path.string() + " (" + libraw_strerror(errorCode) + ")");
}

cv::Mat bitmapToBgr(const libraw_processed_image_t& image) {
    const int depth = image.bits <= 8 ? CV_8U : CV_16U;
    if (image.colors < 3) {
        throw EngineError("RAW-Vorschau hat zu wenige Farbkanäle.");
    }

    const int type = CV_MAKETYPE(depth, image.colors);
    cv::Mat source(image.height, image.width, type, const_cast<unsigned char*>(image.data));
    cv::Mat copy = source.clone();
    cv::Mat result;
    if (image.colors == 3) {
        cv::cvtColor(copy, result, cv::COLOR_RGB2BGR);
    } else {
        cv::cvtColor(copy, result, cv::COLOR_RGBA2BGR);
    }
    return result;
}

cv::Mat resizeToEdge(const cv::Mat& source, const int maxEdge) {
    if (source.empty() || maxEdge <= 0) {
        return source;
    }
    const int largestEdge = std::max(source.cols, source.rows);
    if (largestEdge <= maxEdge) {
        return source;
    }
    const double scale = static_cast<double>(maxEdge) / static_cast<double>(largestEdge);
    cv::Mat resized;
    cv::resize(source, resized, cv::Size(), scale, scale, cv::INTER_AREA);
    return resized;
}

} // namespace

bool RawDecoder::isRaw(const fs::path& path) {
    return kRawExtensions.contains(lowerExtension(path));
}

bool RawDecoder::supports(const fs::path& path) {
    static const std::set<std::string> standardExtensions{
        ".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp",
    };
    const std::string extension = lowerExtension(path);
    return kRawExtensions.contains(extension) || standardExtensions.contains(extension);
}

SourceImage RawDecoder::inspect(const fs::path& path, const bool isDetail, const int originalIndex) {
    SourceImage image;
    image.path = path;
    image.isDetail = isDetail;
    image.originalIndex = originalIndex;

    if (!isRaw(path)) {
        const cv::Mat standardImage = cv::imread(utf8Path(path), cv::IMREAD_UNCHANGED);
        if (standardImage.empty()) {
            throw EngineError("Bilddatei kann nicht gelesen werden: " + path.string());
        }
        image.width = standardImage.cols;
        image.height = standardImage.rows;
        return image;
    }

    LibRaw raw;
    const int openResult = raw.open_file(utf8Path(path).c_str());
    if (openResult != LIBRAW_SUCCESS) {
        throwLibRawError(path, openResult);
    }
    image.width = raw.imgdata.sizes.iwidth;
    image.height = raw.imgdata.sizes.iheight;
    image.focalLengthMm = raw.imgdata.other.focal_len;
    image.iso = raw.imgdata.other.iso_speed;
    image.shutter = raw.imgdata.other.shutter;
    image.aperture = raw.imgdata.other.aperture;
    image.camera = std::string(raw.imgdata.idata.make)+" "+raw.imgdata.idata.model;
    const auto* mul = raw.imgdata.color.cam_mul;
    if (mul[0]>0 && mul[1]>0 && mul[2]>0)
        image.whiteBalance={mul[0]/mul[1],1.f,mul[2]/mul[1],mul[3]>0 ? mul[3]/mul[1] : 1.f};
    if (image.width <= 0 || image.height <= 0) {
        const int unpackResult = raw.unpack();
        if (unpackResult != LIBRAW_SUCCESS) {
            throwLibRawError(path, unpackResult);
        }
        image.width = raw.imgdata.sizes.iwidth;
        image.height = raw.imgdata.sizes.iheight;
    }
    if ((raw.imgdata.sizes.flip & 4) != 0) {
        std::swap(image.width, image.height);
    }
    return image;
}

cv::Mat RawDecoder::loadPreview(const fs::path& path, const int maxEdge) {
    cv::Mat preview;
    if (isRaw(path)) {
        // Use the same active sensor area, orientation and tone curve as the master.
        cv::Mat half = decodeRawFull(path, true);
        half.convertTo(preview, CV_8UC3, 1.0 / 257.0);
    } else {
        preview = cv::imread(utf8Path(path), cv::IMREAD_COLOR);
    }
    if (preview.empty()) {
        throw EngineError("Vorschau konnte nicht erstellt werden: " + path.string());
    }
    return resizeToEdge(preview, maxEdge);
}

cv::Mat RawDecoder::meteringPreview(const SourceImage& source) {
    cv::Mat half=decodeRawFull(source.path,true,false,&source.balance);
    cv::Mat scaled;
    cv::resize(half,scaled,{source.previewWidth,source.previewHeight},0,0,cv::INTER_AREA);
    return scaled;
}

cv::Mat RawDecoder::decodeFull(const SourceImage& source, bool linear) {
    const auto& path=source.path;
    if (isRaw(path)) {
        auto image=decodeRawFull(path,false,linear,&source.balance);
        if (source.balance.enabled) applyRawBalance(image,source.balance,linear);
        return image;
    }
    cv::Mat standardImage = cv::imread(utf8Path(path), cv::IMREAD_UNCHANGED);
    if (standardImage.empty()) {
        throw EngineError("Bilddatei kann nicht gelesen werden: " + path.string());
    }
    if (standardImage.depth() == CV_8U) {
        standardImage.convertTo(standardImage, CV_16U, 257.0);
    }
    if (standardImage.channels() == 4) {
        cv::cvtColor(standardImage, standardImage, cv::COLOR_BGRA2BGR);
    } else if (standardImage.channels() == 1) {
        cv::cvtColor(standardImage, standardImage, cv::COLOR_GRAY2BGR);
    }
    return standardImage;
}

cv::Mat RawDecoder::decodeRawFull(const fs::path& path, bool halfSize, bool linear, const RawBalance* balance) {
    LibRaw raw;
    raw.imgdata.params.half_size = halfSize;
    raw.imgdata.params.output_bps = 16;
    raw.imgdata.params.output_color = linear ? 4 : 1;
    if (linear || (balance && balance->enabled)) {
        raw.imgdata.params.gamm[0] = 1.;
        raw.imgdata.params.gamm[1] = 1.;
    }
    raw.imgdata.params.use_camera_wb = 1;
    if (balance && balance->enabled && balance->neutral[0]>0) {
        raw.imgdata.params.use_camera_wb = 0;
        std::copy(balance->neutral.begin(),balance->neutral.end(),raw.imgdata.params.user_mul);
    }
    raw.imgdata.params.no_auto_bright = 1;
    raw.imgdata.params.user_qual = 3;
    raw.imgdata.params.highlight = 0;

    const int openResult = raw.open_file(utf8Path(path).c_str());
    if (openResult != LIBRAW_SUCCESS) {
        throwLibRawError(path, openResult);
    }
    const int unpackResult = raw.unpack();
    if (unpackResult != LIBRAW_SUCCESS) {
        throwLibRawError(path, unpackResult);
    }
    const int processResult = raw.dcraw_process();
    if (processResult != LIBRAW_SUCCESS) {
        throwLibRawError(path, processResult);
    }
    int makeResult = LIBRAW_SUCCESS;
    libraw_processed_image_t* bitmap = raw.dcraw_make_mem_image(&makeResult);
    if (bitmap == nullptr || makeResult != LIBRAW_SUCCESS) {
        throwLibRawError(path, makeResult);
    }
    cv::Mat result;
    try {
        result = bitmapToBgr(*bitmap);
    } catch (...) {
        LibRaw::dcraw_clear_mem(bitmap);
        throw;
    }
    LibRaw::dcraw_clear_mem(bitmap);
    return result;
}

} // namespace panorama
