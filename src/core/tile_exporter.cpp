#include "core/tile_exporter.hpp"

#include "core/project_types.hpp"

#include <jpeglib.h>
#include <tiffio.h>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

namespace panorama {

struct TileExporter::JpegState {
    jpeg_compress_struct compressor{};
    jpeg_error_mgr errors{};
    FILE* file = nullptr;
    bool started = false;
};

namespace {

FILE* openBinaryWrite(const std::filesystem::path& path) {
#ifdef _WIN32
    return _wfopen(path.wstring().c_str(), L"wb");
#else
    return std::fopen(path.string().c_str(), "wb");
#endif
}

} // namespace

TileExporter::TileExporter(
    const std::optional<std::filesystem::path>& bigTiffPath,
    const std::optional<std::filesystem::path>& jpegPath,
    const int width,
    const int height,
    const int tileSize,
    const int jpegQuality)
    : width_(width), height_(height), tileSize_(tileSize), tilesX_((width + tileSize - 1) / tileSize) {
    if (width <= 0 || height <= 0 || tileSize <= 0 || tileSize % 16 != 0) {
        throw EngineError("Ungültige Größe für den Kachel-Export.");
    }

    if (bigTiffPath.has_value()) {
        tiff_ = TIFFOpenW(bigTiffPath->wstring().c_str(), "w8");
        if (tiff_ == nullptr) {
            throw EngineError("BigTIFF kann nicht erstellt werden: " + bigTiffPath->string());
        }
        TIFFSetField(tiff_, TIFFTAG_IMAGEWIDTH, static_cast<uint32_t>(width_));
        TIFFSetField(tiff_, TIFFTAG_IMAGELENGTH, static_cast<uint32_t>(height_));
        TIFFSetField(tiff_, TIFFTAG_SAMPLESPERPIXEL, 3);
        TIFFSetField(tiff_, TIFFTAG_BITSPERSAMPLE, 16);
        TIFFSetField(tiff_, TIFFTAG_ORIENTATION, ORIENTATION_TOPLEFT);
        TIFFSetField(tiff_, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
        TIFFSetField(tiff_, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_RGB);
        TIFFSetField(tiff_, TIFFTAG_COMPRESSION, COMPRESSION_ADOBE_DEFLATE);
        TIFFSetField(tiff_, TIFFTAG_PREDICTOR, PREDICTOR_HORIZONTAL);
        TIFFSetField(tiff_, TIFFTAG_TILEWIDTH, static_cast<uint32_t>(tileSize_));
        TIFFSetField(tiff_, TIFFTAG_TILELENGTH, static_cast<uint32_t>(tileSize_));
        TIFFSetField(tiff_, TIFFTAG_SOFTWARE, "Panorama Studio");
    }

    if (jpegPath.has_value()) {
        if (!canWriteJpeg(width_, height_, tileSize_)) {
            throw EngineError("JPEG-Export wurde trotz unzulässiger Größe angefordert.");
        }
        jpeg_ = std::make_unique<JpegState>();
        jpeg_->file = openBinaryWrite(*jpegPath);
        if (jpeg_->file == nullptr) {
            throw EngineError("JPEG kann nicht erstellt werden: " + jpegPath->string());
        }
        jpeg_->compressor.err = jpeg_std_error(&jpeg_->errors);
        jpeg_create_compress(&jpeg_->compressor);
        jpeg_stdio_dest(&jpeg_->compressor, jpeg_->file);
        jpeg_->compressor.image_width = width_;
        jpeg_->compressor.image_height = height_;
        jpeg_->compressor.input_components = 3;
        jpeg_->compressor.in_color_space = JCS_RGB;
        jpeg_set_defaults(&jpeg_->compressor);
        // 4:4:4 preserves fine coloured detail in foliage and along ridgelines.
        for (int i = 0; i < 3; ++i) {
            jpeg_->compressor.comp_info[i].h_samp_factor = 1;
            jpeg_->compressor.comp_info[i].v_samp_factor = 1;
        }
        jpeg_set_quality(&jpeg_->compressor, std::clamp(jpegQuality, 1, 100), TRUE);
        jpeg_start_compress(&jpeg_->compressor, TRUE);
        jpeg_->started = true;
        jpegTiles_.resize(tilesX_);
    }
}

TileExporter::~TileExporter() {
    try {
        finish();
    } catch (...) {
    }
}

bool TileExporter::canWriteJpeg(const int width, const int height, const int tileSize) {
    constexpr int kJpegDimensionLimit = 65500;
    constexpr std::size_t kMaxBufferedRowBytes = 768ULL * 1024ULL * 1024ULL;
    return width > 0 && height > 0 && width <= kJpegDimensionLimit && height <= kJpegDimensionLimit
        && static_cast<std::size_t>(width) * static_cast<std::size_t>(tileSize) * 3U <= kMaxBufferedRowBytes;
}

void TileExporter::beginRow(const int tileY) {
    if (finished_) {
        throw EngineError("Export wurde bereits abgeschlossen.");
    }
    if (activeTileRow_ != -1) {
        throw EngineError("Vor dem Start einer neuen Kachelzeile fehlt endRow().");
    }
    activeTileRow_ = tileY;
    if (jpeg_) {
        std::fill(jpegTiles_.begin(), jpegTiles_.end(), cv::Mat{});
    }
}

void TileExporter::writeTile(const int tileX, const int tileY, const cv::Mat& bgr16, const cv::Mat& view) {
    if (activeTileRow_ != tileY) {
        throw EngineError("Kachel wird außerhalb der aktiven Exportzeile geschrieben.");
    }
    if (bgr16.empty() || bgr16.type() != CV_16UC3) {
        throw EngineError("Exportkachel muss ein 16-Bit-BGR-Bild sein.");
    }
    writeTiffTile(tileX, tileY, bgr16);
    if (jpeg_) {
        cv::Mat bgr8;
        (view.empty() ? bgr16 : view).convertTo(bgr8, CV_8UC3, 1.0 / 257.0);
        cv::cvtColor(bgr8, jpegTiles_.at(tileX), cv::COLOR_BGR2RGB);
    }
}

void TileExporter::endRow() {
    if (activeTileRow_ == -1) {
        throw EngineError("Es gibt keine offene Kachelzeile.");
    }
    if (jpeg_) {
        writeJpegRow();
    }
    activeTileRow_ = -1;
}

void TileExporter::writeTiffTile(const int tileX, const int tileY, const cv::Mat& bgr16) {
    if (tiff_ == nullptr) {
        return;
    }
    const int validWidth = std::min(tileSize_, width_ - tileX * tileSize_);
    const int validHeight = std::min(tileSize_, height_ - tileY * tileSize_);
    cv::Mat padded(tileSize_, tileSize_, CV_16UC3, cv::Scalar::all(0));
    bgr16(cv::Rect(0, 0, validWidth, validHeight)).copyTo(padded(cv::Rect(0, 0, validWidth, validHeight)));
    cv::cvtColor(padded, padded, cv::COLOR_BGR2RGB);
    const ttile_t tile = TIFFComputeTile(tiff_, tileX * tileSize_, tileY * tileSize_, 0, 0);
    const auto byteCount = static_cast<tsize_t>(padded.total() * padded.elemSize());
    if (TIFFWriteEncodedTile(tiff_, tile, padded.data, byteCount) == -1) {
        throw EngineError("BigTIFF-Kachel konnte nicht geschrieben werden.");
    }
}

void TileExporter::writeJpegRow() {
    const int rowStart = activeTileRow_ * tileSize_;
    const int validHeight = std::min(tileSize_, height_ - rowStart);
    std::vector<JSAMPLE> scanline(static_cast<std::size_t>(width_) * 3U);
    for (int row = 0; row < validHeight; ++row) {
        int offset = 0;
        for (int tileX = 0; tileX < tilesX_; ++tileX) {
            const int validWidth = std::min(tileSize_, width_ - tileX * tileSize_);
            const cv::Mat& tile = jpegTiles_.at(tileX);
            if (tile.empty()) {
                std::memset(scanline.data() + offset, 0, static_cast<std::size_t>(validWidth) * 3U);
            } else {
                std::memcpy(scanline.data() + offset, tile.ptr(row), static_cast<std::size_t>(validWidth) * 3U);
            }
            offset += validWidth * 3;
        }
        JSAMPROW pointer = scanline.data();
        jpeg_write_scanlines(&jpeg_->compressor, &pointer, 1);
    }
}

void TileExporter::finish() {
    if (finished_) {
        return;
    }
    if (activeTileRow_ != -1) {
        endRow();
    }
    if (tiff_ != nullptr) {
        TIFFClose(tiff_);
        tiff_ = nullptr;
    }
    if (jpeg_) {
        if (jpeg_->started) {
            jpeg_finish_compress(&jpeg_->compressor);
            jpeg_->started = false;
        }
        jpeg_destroy_compress(&jpeg_->compressor);
        if (jpeg_->file != nullptr) {
            std::fclose(jpeg_->file);
            jpeg_->file = nullptr;
        }
        jpeg_.reset();
    }
    finished_ = true;
}

} // namespace panorama
