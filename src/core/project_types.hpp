#pragma once

#include <atomic>
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace panorama {

namespace fs = std::filesystem;

enum class Projection {
    Spherical,
    Cylindrical,
    Planar,
};

struct RenderSettings {
    Projection projection = Projection::Spherical;
    int previewMaxEdge = 1400;
    int jpegQuality = 96;
    int tileSize = 512;
    int memoryBudgetGiB = 12;
    int featureRange = 12;
    int gridColumns = 0;
    int maxQualityAttempts = 3;
    int featherPixels = 96;
    bool exportDng = false;
    int threads = 0;
    bool exportBigTiff = true;
    bool exportJpeg = true;
    bool viewJpeg = false;
    bool analysisOnly = false;
};

struct RejectedDetailImage {
    fs::path path;
    std::string reason;
};

struct PanoramaProject {
    fs::path baseDirectory;
    fs::path detailDirectory;
    fs::path workDirectory;
    fs::path outputDirectory;
    std::string exportName = "panorama";
    RenderSettings settings;
};

struct ProgressUpdate {
    std::string phase;
    std::string message;
    int completed = 0;
    int total = 0;
};

using ProgressCallback = std::function<void(const ProgressUpdate&)>;

struct RenderResult {
    fs::path projectFile;
    fs::path previewFile;
    fs::path qualityReportFile;
    std::optional<fs::path> dngFile;
    std::optional<fs::path> bigTiffFile;
    std::optional<fs::path> jpegFile;
    int panoramaWidth = 0;
    int panoramaHeight = 0;
    int connectedImages = 0;
    int inputImages = 0;
    int detailInputs = 0;
    int memoryBudgetGiB = 0;
    std::uint64_t peakTrackedMemoryBytes = 0;
    int largestResidentBatch = 0;
    double qualityScore = 0.0;
    std::vector<RejectedDetailImage> rejectedDetailImages;
    std::vector<std::string> warnings;
};

struct RawBalance {
    // Scale samples while they are linear. The display curve never enters DNG.
    double scale = 1.;
    double lift = 1.;
    std::array<float,4> neutral{};
    bool enabled = false;
};

struct SourceImage {
    fs::path path;
    bool isDetail = false;
    int originalIndex = -1;
    int width = 0;
    int height = 0;
    int previewWidth = 0;
    int previewHeight = 0;
    double focalLengthMm = 0.0;
    double iso = 0., shutter = 0., aperture = 0.;
    std::string camera;
    std::array<float,4> whiteBalance{};
    RawBalance balance;
};

struct EngineError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

} // namespace panorama
