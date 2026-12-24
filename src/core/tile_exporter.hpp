#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

#include <opencv2/core.hpp>

typedef struct tiff TIFF;

namespace panorama {

class TileExporter {
public:
    TileExporter(
        const std::optional<std::filesystem::path>& bigTiffPath,
        const std::optional<std::filesystem::path>& jpegPath,
        int width,
        int height,
        int tileSize,
        int jpegQuality);
    ~TileExporter();

    TileExporter(const TileExporter&) = delete;
    TileExporter& operator=(const TileExporter&) = delete;

    void beginRow(int tileY);
    void writeTile(int tileX, int tileY, const cv::Mat& bgr16, const cv::Mat& view = {});
    void endRow();
    void finish();

    [[nodiscard]] static bool canWriteJpeg(int width, int height, int tileSize);

private:
    struct JpegState;

    void writeTiffTile(int tileX, int tileY, const cv::Mat& bgr16);
    void writeJpegRow();

    TIFF* tiff_ = nullptr;
    std::unique_ptr<JpegState> jpeg_;
    int width_ = 0;
    int height_ = 0;
    int tileSize_ = 0;
    int tilesX_ = 0;
    int activeTileRow_ = -1;
    bool finished_ = false;
    std::vector<cv::Mat> jpegTiles_;
};

} // namespace panorama
