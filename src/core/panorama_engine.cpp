#include "core/panorama_engine.hpp"

#include "core/project_store.hpp"
#include "core/raw_decoder.hpp"
#include "core/exposure_balance.hpp"
#include "core/lens_alignment.hpp"
#include "core/linear_dng.hpp"
#include "core/tile_blend.hpp"
#include <fstream>
#include "core/tile_exporter.hpp"

#include <QDateTime>
#include <QSaveFile>
#include <QCryptographicHash>
#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QString>

#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/stitching.hpp>
#include <opencv2/stitching/detail/exposure_compensate.hpp>
#include <opencv2/stitching/detail/matchers.hpp>
#include <opencv2/stitching/detail/seam_finders.hpp>
#include <opencv2/stitching/warpers.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <cstdio>
#include <iomanip>
#include <limits>
#include <numeric>
#include <regex>
#include <set>
#include <sstream>
#include <thread>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace panorama {
namespace {

struct StitchCandidate {
    cv::Ptr<cv::Stitcher> stitcher;
    std::vector<int> component;
    std::vector<cv::detail::CameraParams> cameras;
    cv::Mat preview;
    double score = -std::numeric_limits<double>::infinity();
    double cameraScale = 1.0;
    int attempt = 0;
    std::optional<LensAlignment> lens;
};

struct LayoutImage {
    SourceImage source;
    cv::Mat cameraK;
    cv::Mat rotation;
    cv::Rect roi;
    cv::Mat offsets;
};

struct RenderLayout {
    std::vector<LayoutImage> images;
    cv::Ptr<cv::detail::RotationWarper> warper;
    double radial = 0;
    float warperScale = 0.0F;
    int originX = 0;
    int originY = 0;
    int width = 0;
    int height = 0;
};

struct BaseRegistration {
    SourceImage source;
    cv::Mat homographyToDetailPreview;
    int inliers = 0;
    double inlierRatio = 0.0;
};

struct BlendParameter {
    cv::Mat gainField;
    fs::path seamMaskPath;
};

struct PreviewMosaic {
    cv::Mat image;
    cv::Mat coverage;
};

struct BlendPreparation {
    std::vector<BlendParameter> parameters;
    cv::Mat preview;
};

class MemoryBudgetTracker {
public:
    explicit MemoryBudgetTracker(const int gibibytes)
        : limitBytes_(static_cast<std::uint64_t>(gibibytes) * 1024ULL * 1024ULL * 1024ULL),
          batchTargetBytes_(limitBytes_ * 60ULL / 100ULL) {
    }

    [[nodiscard]] std::uint64_t batchTargetBytes() const {
        return batchTargetBytes_;
    }

    void beginBatch(const std::uint64_t reservedBytes, const int imageCount) {
        activeBytes_ = reservedBytes;
        largestBatch_ = std::max(largestBatch_, imageCount);
        peakBytes_ = std::max(peakBytes_, activeBytes_);
    }

    void observeTransient(const std::uint64_t bytes) {
        peakBytes_ = std::max(peakBytes_, activeBytes_ + bytes);
    }

    void endBatch() {
        activeBytes_ = 0;
    }

    [[nodiscard]] std::uint64_t peakBytes() const {
        return peakBytes_;
    }

    [[nodiscard]] int largestBatch() const {
        return largestBatch_;
    }

private:
    std::uint64_t limitBytes_ = 0;
    std::uint64_t batchTargetBytes_ = 0;
    std::uint64_t activeBytes_ = 0;
    std::uint64_t peakBytes_ = 0;
    int largestBatch_ = 0;
};

struct DecodedDetailFrame {
    std::size_t layoutIndex = 0;
    cv::Mat image;
};

constexpr float kWeightEpsilon = 1.0e-6F;

void report(const ProgressCallback& callback, const std::string& phase, const std::string& message, const int completed = 0, const int total = 0) {
    if (callback) {
        callback(ProgressUpdate{phase, message, completed, total});
    }
}

void throwIfCancelled(const std::atomic_bool& cancelRequested) {
    if (cancelRequested.load()) {
        throw EngineError("Verarbeitung wurde durch den Benutzer abgebrochen.");
    }
}

std::string pathString(const fs::path& path) {
    return path.string();
}

std::string stableHash(const std::string& value) {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const unsigned char character : value) {
        hash ^= character;
        hash *= 1099511628211ULL;
    }
    std::ostringstream stream;
    stream << std::hex << std::setfill('0') << std::setw(16) << hash;
    return stream.str();
}

std::vector<fs::path> discoverImages(const fs::path& directory) {
    if (!fs::exists(directory) || !fs::is_directory(directory)) {
        throw EngineError("Bildordner existiert nicht: " + pathString(directory));
    }
    std::vector<fs::path> images;
    std::error_code error;
    for (fs::recursive_directory_iterator iterator(directory, fs::directory_options::skip_permission_denied, error), end;
         iterator != end; iterator.increment(error)) {
        if (error) {
            error.clear();
            continue;
        }
        if (iterator->is_regular_file(error) && !error && RawDecoder::supports(iterator->path())) {
            images.push_back(iterator->path());
        }
    }
    std::sort(images.begin(), images.end(), [](const fs::path& left, const fs::path& right) {
        return left.filename().string() < right.filename().string();
    });
    if (images.empty()) {
        throw EngineError("Der Bildordner enthält keine unterstützten RAW- oder Bilddateien: " + pathString(directory));
    }
    return images;
}

std::string previewKey(const fs::path& path, const int maxEdge) {
    std::error_code error;
    const auto size = fs::file_size(path, error);
    const auto changed = fs::last_write_time(path, error).time_since_epoch().count();
    return stableHash(pathString(path) + ":" + std::to_string(size) + ":" + std::to_string(changed) + ":" + std::to_string(maxEdge));
}

cv::Ptr<cv::WarperCreator> createWarperCreator(const Projection projection) {
    switch (projection) {
    case Projection::Spherical:
        return cv::makePtr<cv::SphericalWarper>();
    case Projection::Cylindrical:
        return cv::makePtr<cv::CylindricalWarper>();
    case Projection::Planar:
        return cv::makePtr<cv::PlaneWarper>();
    }
    return cv::makePtr<cv::SphericalWarper>();
}

cv::Mat thumbnailSignature(const cv::Mat& image) {
    cv::Mat gray;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    cv::resize(gray, gray, cv::Size(48, 48), 0.0, 0.0, cv::INTER_AREA);
    gray.convertTo(gray, CV_32F, 1.0 / 255.0);
    gray -= cv::mean(gray)[0];
    const double magnitude = cv::norm(gray, cv::NORM_L2);
    if (magnitude > 1.0e-6) {
        gray *= 1.0 / magnitude;
    }
    return gray.reshape(1, 1);
}

cv::UMat createMatchingMask(
    const std::vector<SourceImage>& sources,
    const std::vector<cv::Mat>& previews,
    const int range,
    const bool exhaustive) {
    const int count = static_cast<int>(sources.size());
    cv::Mat mask = cv::Mat::zeros(count, count, CV_8U);
    const int safeRange = std::max(2, range);
    std::vector<cv::Mat> signatures;
    signatures.reserve(previews.size());
    for (const cv::Mat& preview : previews) {
        signatures.push_back(thumbnailSignature(preview));
    }
    const auto connect = [&mask](const int first, const int second) {
        mask.at<unsigned char>(first, second) = 1;
        mask.at<unsigned char>(second, first) = 1;
    };

    std::vector<int> detailIndices;
    std::vector<int> baseIndices;
    for (int index = 0; index < count; ++index) {
        mask.at<unsigned char>(index, index) = 1;
        (sources[index].isDetail ? detailIndices : baseIndices).push_back(index);
    }

    for (const int detailIndex : detailIndices) {
        if (exhaustive) {
            for (const int otherIndex : detailIndices) {
                if (detailIndex != otherIndex && std::abs(detailIndex - otherIndex) <= safeRange) {
                    connect(detailIndex, otherIndex);
                }
            }
            continue;
        }
        std::vector<std::pair<double, int>> candidates;
        for (const int otherIndex : detailIndices) {
            if (detailIndex == otherIndex || std::abs(detailIndex - otherIndex) > safeRange) {
                continue;
            }
            candidates.emplace_back(cv::norm(signatures[detailIndex], signatures[otherIndex], cv::NORM_L2), otherIndex);
        }
        std::sort(candidates.begin(), candidates.end());
        for (int candidate = 0; candidate < std::min(4, static_cast<int>(candidates.size())); ++candidate) {
            connect(detailIndex, candidates[candidate].second);
        }
        for (const int adjacent : {detailIndex - 1, detailIndex + 1}) {
            if (adjacent >= 0 && adjacent < count && sources[adjacent].isDetail) {
                connect(detailIndex, adjacent);
            }
        }
    }

    for (const int baseIndex : baseIndices) {
        std::vector<std::pair<double, int>> candidates;
        for (const int detailIndex : detailIndices) {
            candidates.emplace_back(cv::norm(signatures[baseIndex], signatures[detailIndex], cv::NORM_L2), detailIndex);
        }
        std::sort(candidates.begin(), candidates.end());
        for (int candidate = 0; candidate < std::min(4, static_cast<int>(candidates.size())); ++candidate) {
            connect(baseIndex, candidates[candidate].second);
        }
        for (int candidate = 0; candidate < std::min(safeRange, static_cast<int>(detailIndices.size())); ++candidate) {
            connect(baseIndex, detailIndices[candidate]);
        }
    }
    return mask.getUMat(cv::ACCESS_READ);
}

cv::UMat createSnakeGridMatchingMask(const int imageCount, const int columns) {
    if (columns < 2) {
        throw EngineError("Eine Rasterbreite muss mindestens zwei Spalten haben.");
    }
    cv::Mat mask = cv::Mat::zeros(imageCount, imageCount, CV_8U);
    const auto indexFor = [imageCount, columns](const int row, const int visualColumn) {
        if (row < 0 || visualColumn < 0 || visualColumn >= columns) {
            return -1;
        }
        const int sequenceColumn = row % 2 == 0 ? visualColumn : columns - 1 - visualColumn;
        const int index = row * columns + sequenceColumn;
        return index < imageCount ? index : -1;
    };
    const auto connect = [&mask](const int first, const int second) {
        if (first >= 0 && second >= 0) {
            mask.at<unsigned char>(first, second) = 1;
            mask.at<unsigned char>(second, first) = 1;
        }
    };
    for (int index = 0; index < imageCount; ++index) {
        mask.at<unsigned char>(index, index) = 1;
        const int row = index / columns;
        const int sequenceColumn = index % columns;
        const int visualColumn = row % 2 == 0 ? sequenceColumn : columns - 1 - sequenceColumn;
        connect(index, indexFor(row, visualColumn - 1));
        connect(index, indexFor(row, visualColumn + 1));
        connect(index, indexFor(row - 1, visualColumn));
        connect(index, indexFor(row + 1, visualColumn));
    }
    return mask.getUMat(cv::ACCESS_READ);
}

double sharpnessScore(const cv::Mat& image) {
    if (image.empty()) {
        return 0.0;
    }
    cv::Mat gray;
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    cv::Mat laplacian;
    cv::Laplacian(gray, laplacian, CV_32F);
    cv::Scalar mean;
    cv::Scalar deviation;
    cv::meanStdDev(laplacian, mean, deviation);
    return deviation[0];
}

double registrationWorkScale(const std::vector<cv::Mat>& images, const double megapixels) {
    if (images.empty() || images.front().empty() || megapixels <= 0.0) {
        return 1.0;
    }
    const double pixelCount = static_cast<double>(images.front().total());
    if (pixelCount <= 0.0) {
        return 1.0;
    }
    return std::min(1.0, std::sqrt(megapixels * 1000000.0 / pixelCount));
}

std::uint64_t estimatedResidentBytes(const SourceImage& image) {
    const std::uint64_t pixels = static_cast<std::uint64_t>(std::max(1, image.width)) * static_cast<std::uint64_t>(std::max(1, image.height));
    return pixels * 32ULL;
}

void validateFullResolutionImage(const cv::Mat& image, const SourceImage& source) {
    if (image.cols != source.width || image.rows != source.height) {
        throw EngineError("Die RAW-Entwicklung liefert eine andere Bildgroesse als die Analyse: " + pathString(source.path));
    }
    if (image.type() != CV_16UC3) {
        throw EngineError("Die RAW-Entwicklung lieferte kein 16-Bit-Farbbild: " + pathString(source.path));
    }
}

std::vector<DecodedDetailFrame> decodeDetailBatch(
    const std::vector<LayoutImage>& images,
    const std::size_t first,
    const std::size_t last,
    bool linear,
    std::atomic_bool& cancelRequested) {
    const std::size_t count = last - first;
    std::vector<DecodedDetailFrame> frames(count);
    std::vector<std::exception_ptr> failures(count);
    std::atomic_size_t next{0};
    const unsigned int hardwareThreads = std::thread::hardware_concurrency();
    const unsigned int workerCount = std::min(
        static_cast<unsigned int>(count),
        std::min(unsigned(cv::getNumThreads()), std::max(1U, std::min(4U, hardwareThreads / 4))));
    const int decoderThreads=std::max(1,cv::getNumThreads()/int(workerCount));
    std::vector<std::thread> workers;
    workers.reserve(workerCount);
    for (unsigned int worker = 0; worker < workerCount; ++worker) {
        workers.emplace_back([&]() {
#ifdef _OPENMP
            // LibRaw parallelises each development internally as well.
            omp_set_num_threads(decoderThreads);
#endif
            while (true) {
                const std::size_t offset = next.fetch_add(1);
                if (offset >= count) {
                    return;
                }
                try {
                    throwIfCancelled(cancelRequested);
                    const LayoutImage& layoutImage = images.at(first + offset);
                    cv::Mat decoded = RawDecoder::decodeFull(layoutImage.source, linear);
                    validateFullResolutionImage(decoded, layoutImage.source);
                    frames.at(offset) = DecodedDetailFrame{first + offset, std::move(decoded)};
                } catch (...) {
                    failures.at(offset) = std::current_exception();
                    return;
                }
            }
        });
    }
    for (std::thread& worker : workers) {
        worker.join();
    }
    for (const std::exception_ptr& failure : failures) {
        if (failure) {
            std::rethrow_exception(failure);
        }
    }
    throwIfCancelled(cancelRequested);
    return frames;
}

StitchCandidate selectBestLayout(
    const std::vector<SourceImage>& sources,
    const std::vector<cv::Mat>& previews,
    const PanoramaProject& project,
    const ProgressCallback& progress,
    std::atomic_bool& cancelRequested,
    const fs::path& reportsDirectory,
    std::vector<std::string>& warnings,
    const std::set<int>& excludedSourceIndices,
    const bool allowAutomaticGridSearch) {
    const int attemptCount = std::max(1, project.settings.maxQualityAttempts);
    std::set<int> usedRanges;
    StitchCandidate best;
    std::vector<SourceImage> detailSources;
    std::vector<cv::Mat> detailPreviews;
    std::vector<int> detailSourceIndices;
    for (int index = 0; index < static_cast<int>(sources.size()); ++index) {
        if (sources[index].isDetail && !excludedSourceIndices.contains(index)) {
            detailSources.push_back(sources[index]);
            detailPreviews.push_back(previews[index]);
            detailSourceIndices.push_back(index);
        }
    }
    if (detailSources.size() < 2) {
        throw EngineError("Für die Detail-Ebene werden mindestens zwei Telebilder benötigt.");
    }
    const bool useGridMask = project.settings.gridColumns >= 2;
    if (project.settings.gridColumns > static_cast<int>(detailSources.size())) {
        throw EngineError("Die angegebene Rasterspaltenzahl ist größer als die Anzahl der Telebilder.");
    }
    const auto& first = detailSources.front();
    const int edge = std::max(detailPreviews.front().cols, detailPreviews.front().rows);
    if (!useGridMask && detailSources.size() <= 128 && first.focalLengthMm >= 35 &&
        std::all_of(detailSources.begin(), detailSources.end(), [&](const SourceImage& s) {
            return s.width == first.width && s.height == first.height &&
                   s.previewWidth == first.previewWidth && s.previewHeight == first.previewHeight &&
                   std::abs(s.focalLengthMm - first.focalLengthMm) < .1;
        })) {
        auto fit = alignLens(detailPreviews, first.focalLengthMm * edge / 36., progress, cancelRequested);
        if (fit.indices.size() >= 2 && fit.indices.size() * 4 >= detailSources.size() * 3 && fit.p90Error < 3.) {
            for (size_t i = 0; i < fit.indices.size(); ++i) {
                best.component.push_back(detailSourceIndices.at(fit.indices[i]));
                cv::detail::CameraParams camera;
                camera.focal = fit.focal;
                camera.ppx = (first.previewWidth - 1) * .5;
                camera.ppy = (first.previewHeight - 1) * .5;
                camera.R = fit.rotations[i];
                best.cameras.push_back(camera);
            }
            best.lens = fit;
            best.attempt = 1;
            report(progress, "Objektiv", std::to_string(fit.indices.size()) + " Telebilder, "
                + std::to_string(fit.controls) + " Kontrollpunkte, Median in Vorschau-Pixeln " + std::to_string(fit.medianError));
            return best;
        }
        warnings.push_back("Gemeinsames Objektivmodell nicht stabil genug. Alternative Ausrichtung wird verwendet.");
    }
    constexpr double kRegistrationMegaPixels = 0.9;
    int selectedAutomaticGridColumns = 0;

    for (int attempt = 0; attempt < attemptCount; ++attempt) {
        throwIfCancelled(cancelRequested);
        const int multiplier = attempt == 0 ? 1 : (attempt == 1 ? 2 : 3);
        const bool exhaustive = !useGridMask && attemptCount >= 3 && attempt == attemptCount - 1 && detailSources.size() <= 128;
        const int range = exhaustive
            ? static_cast<int>(detailSources.size())
            : std::clamp(project.settings.featureRange * multiplier, 4, 48);
        if (!usedRanges.insert(range).second) {
            continue;
        }

        report(progress, "Ausrichten", "Qualitätsversuch " + std::to_string(attempt + 1) + " von " + std::to_string(attemptCount), attempt, attemptCount);
        cv::Ptr<cv::Stitcher> stitcher = cv::Stitcher::create(cv::Stitcher::PANORAMA);
        stitcher->setWarper(createWarperCreator(project.settings.projection));
        stitcher->setFeaturesFinder(cv::SIFT::create(1800 + attempt * 700));
        const float matchConfidence = useGridMask ? 0.4F : (attempt == 0 ? 0.65F : (attempt == 1 ? 0.5F : 0.4F));
        if (useGridMask || exhaustive) {
            stitcher->setFeaturesMatcher(cv::makePtr<cv::detail::BestOf2NearestMatcher>(false, matchConfidence, 8, 8));
        } else {
            stitcher->setFeaturesMatcher(cv::makePtr<cv::detail::BestOf2NearestRangeMatcher>(range, false, matchConfidence, 8, 8));
        }
        stitcher->setMatchingMask(useGridMask
            ? createSnakeGridMatchingMask(static_cast<int>(detailSources.size()), project.settings.gridColumns)
            : createMatchingMask(detailSources, detailPreviews, range, exhaustive));
        auto adjuster = cv::makePtr<cv::detail::BundleAdjusterRay>();
        adjuster->setConfThresh(0.15);
        adjuster->setTermCriteria(cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 120, 1.0e-6));
        stitcher->setBundleAdjuster(adjuster);
        stitcher->setRegistrationResol(kRegistrationMegaPixels);
        stitcher->setSeamEstimationResol(0.15);
        stitcher->setCompositingResol(0.45);
        stitcher->setPanoConfidenceThresh((exhaustive || useGridMask) ? 0.3 : 0.6);
        stitcher->setWaveCorrection(true);

        const cv::Stitcher::Status transformStatus = stitcher->estimateTransform(detailPreviews);
        if (transformStatus != cv::Stitcher::OK) {
            warnings.push_back("Ausrichtungsversuch " + std::to_string(attempt + 1) + " konnte keine stabile Geometrie bestimmen.");
            continue;
        }

        const std::vector<int> detailComponent = stitcher->component();
        if (detailComponent.size() < 2) {
            warnings.push_back("Ausrichtungsversuch " + std::to_string(attempt + 1) + " verbindet zu wenige Telebilder.");
            continue;
        }

        const double detailCoverage = static_cast<double>(detailComponent.size()) / detailSources.size();
        const double score = detailCoverage * 10000.0 - attempt;
        if (score > best.score) {
            best.stitcher = stitcher;
            best.component.clear();
            for (const int detailIndex : detailComponent) {
                best.component.push_back(detailSourceIndices.at(detailIndex));
            }
            best.cameras = stitcher->cameras();
            best.preview = detailPreviews.at(detailComponent.front());
            best.score = score;
            best.cameraScale = registrationWorkScale(detailPreviews, kRegistrationMegaPixels);
            best.attempt = attempt + 1;
        }
    }

    if (!useGridMask && allowAutomaticGridSearch && detailSources.size() <= 128) {
        StitchCandidate bestGrid;
        const int maximumColumns = std::min(16, std::max(2, static_cast<int>(detailSources.size() / 2)));
        for (int columns = 2; columns <= maximumColumns; ++columns) {
            throwIfCancelled(cancelRequested);
            report(progress, "Raster erkennen", "Prüfe Schlangenraster mit " + std::to_string(columns) + " Spalten", columns - 1, maximumColumns - 1);
            cv::Ptr<cv::Stitcher> stitcher = cv::Stitcher::create(cv::Stitcher::PANORAMA);
            stitcher->setWarper(createWarperCreator(project.settings.projection));
            stitcher->setFeaturesFinder(cv::SIFT::create(2600));
            stitcher->setFeaturesMatcher(cv::makePtr<cv::detail::BestOf2NearestMatcher>(false, 0.4F, 8, 8));
            stitcher->setMatchingMask(createSnakeGridMatchingMask(static_cast<int>(detailSources.size()), columns));
            auto adjuster = cv::makePtr<cv::detail::BundleAdjusterRay>();
            adjuster->setConfThresh(0.15);
            adjuster->setTermCriteria(cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 120, 1.0e-6));
            stitcher->setBundleAdjuster(adjuster);
            stitcher->setRegistrationResol(kRegistrationMegaPixels);
            stitcher->setSeamEstimationResol(0.15);
            stitcher->setCompositingResol(0.45);
            stitcher->setPanoConfidenceThresh(0.3);
            stitcher->setWaveCorrection(true);
            if (stitcher->estimateTransform(detailPreviews) != cv::Stitcher::OK) {
                continue;
            }
            const std::vector<int> detailComponent = stitcher->component();
            if (detailComponent.size() < 2) {
                continue;
            }
            const double score = static_cast<double>(detailComponent.size()) / detailSources.size() * 10000.0;
            if (score > bestGrid.score) {
                bestGrid.stitcher = stitcher;
                bestGrid.component.clear();
                for (const int detailIndex : detailComponent) {
                    bestGrid.component.push_back(detailSourceIndices.at(detailIndex));
                }
                bestGrid.cameras = stitcher->cameras();
                bestGrid.preview = detailPreviews.at(detailComponent.front());
                bestGrid.score = score;
                bestGrid.cameraScale = registrationWorkScale(detailPreviews, kRegistrationMegaPixels);
                bestGrid.attempt = 1;
                selectedAutomaticGridColumns = columns;
            }
        }
        if (bestGrid.stitcher && bestGrid.score >= 8500.0 && bestGrid.score > best.score) {
            best = std::move(bestGrid);
        } else {
            selectedAutomaticGridColumns = 0;
        }
    }

    if (selectedAutomaticGridColumns > 0) {
        warnings.push_back("Automatische Rastererkennung verwendet " + std::to_string(selectedAutomaticGridColumns) + " Spalten.");
    }

    if (!best.stitcher) {
        std::ostringstream details;
        for (const std::string& warning : warnings) {
            details << " " << warning;
        }
        throw EngineError("Die Weitwinkel- und Telebilder konnten nicht zuverlässig verbunden werden. Achte auf sichtbare Überlappung und scharfe, strukturreiche Bildbereiche." + details.str());
    }
    return best;
}

RenderLayout buildRenderLayout(
    const StitchCandidate& candidate,
    const std::vector<SourceImage>& sources,
    const std::vector<cv::Mat>& previews,
    const Projection projection) {
    if (candidate.component.size() != candidate.cameras.size()) {
        throw EngineError("Die ermittelte Kamerageometrie ist unvollständig.");
    }

    std::vector<double> fullFocals;
    std::vector<LayoutImage> images;
    images.reserve(candidate.component.size());
    for (std::size_t cameraIndex = 0; cameraIndex < candidate.component.size(); ++cameraIndex) {
        const int sourceIndex = candidate.component.at(cameraIndex);
        const SourceImage& source = sources.at(sourceIndex);
        const cv::Mat& preview = previews.at(sourceIndex);
        if (source.width <= 0 || source.height <= 0 || preview.empty()) {
            throw EngineError("Bildgröße für die Vollauflösung ist ungültig: " + pathString(source.path));
        }

        const double previewScaleX = static_cast<double>(source.width) / preview.cols;
        const double previewScaleY = static_cast<double>(source.height) / preview.rows;
        const double cameraScale = std::max(candidate.cameraScale, 1.0e-6);
        const double scaleX = previewScaleX / cameraScale;
        const double scaleY = previewScaleY / cameraScale;
        cv::Mat cameraK = candidate.cameras.at(cameraIndex).K();
        cameraK.convertTo(cameraK, CV_32F);
        cameraK.at<float>(0, 0) *= static_cast<float>(scaleX);
        cameraK.at<float>(0, 2) *= static_cast<float>(scaleX);
        cameraK.at<float>(1, 1) *= static_cast<float>(scaleY);
        cameraK.at<float>(1, 2) *= static_cast<float>(scaleY);
        cameraK.at<float>(2, 2) = 1.0F;
        if (candidate.lens) {
            cameraK.at<float>(0, 2) = (source.width-1)*.5f;
            cameraK.at<float>(1, 2) = (source.height-1)*.5f;
        }

        cv::Mat rotation;
        candidate.cameras.at(cameraIndex).R.convertTo(rotation, CV_32F);
        fullFocals.push_back((cameraK.at<float>(0, 0) + cameraK.at<float>(1, 1)) * 0.5);
        images.push_back(LayoutImage{source, cameraK, rotation, {},
            candidate.lens ? candidate.lens->offsets.at(cameraIndex) : cv::Mat{}});
    }

    std::sort(fullFocals.begin(), fullFocals.end());
    const float warperScale = static_cast<float>(fullFocals.at(fullFocals.size() / 2));
    if (!std::isfinite(warperScale) || warperScale <= 0.0F) {
        throw EngineError("Ungültige Brennweiten-Schätzung für die Projektion.");
    }

    RenderLayout layout;
    layout.images = std::move(images);
    layout.radial = candidate.lens ? candidate.lens->radial : 0.;
    layout.warperScale = warperScale;
    layout.warper = createWarperCreator(projection)->create(warperScale);

    std::int64_t minX = std::numeric_limits<std::int64_t>::max();
    std::int64_t minY = std::numeric_limits<std::int64_t>::max();
    std::int64_t maxX = std::numeric_limits<std::int64_t>::min();
    std::int64_t maxY = std::numeric_limits<std::int64_t>::min();
    for (LayoutImage& image : layout.images) {
        image.roi = layout.warper->warpRoi(cv::Size(image.source.width, image.source.height), image.cameraK, image.rotation);
        minX = std::min(minX, static_cast<std::int64_t>(image.roi.x));
        minY = std::min(minY, static_cast<std::int64_t>(image.roi.y));
        maxX = std::max(maxX, static_cast<std::int64_t>(image.roi.x) + image.roi.width);
        maxY = std::max(maxY, static_cast<std::int64_t>(image.roi.y) + image.roi.height);
    }
    const std::int64_t width = maxX - minX;
    const std::int64_t height = maxY - minY;
    if (width <= 0 || height <= 0 || width > std::numeric_limits<int>::max() || height > std::numeric_limits<int>::max()) {
        throw EngineError("Das berechnete Panorama ist zu groß für diese Version.");
    }
    layout.originX = static_cast<int>(minX);
    layout.originY = static_cast<int>(minY);
    layout.width = static_cast<int>(width);
    layout.height = static_cast<int>(height);
    return layout;
}

RenderLayout buildPreviewLayout(
    const StitchCandidate& candidate,
    const std::vector<SourceImage>& sources,
    const std::vector<cv::Mat>& previews,
    const Projection projection) {
    if (candidate.component.size() != candidate.cameras.size()) {
        throw EngineError("Die Vorschau-Kamerageometrie ist unvollständig.");
    }

    std::vector<double> focals;
    std::vector<LayoutImage> images;
    images.reserve(candidate.component.size());
    for (std::size_t cameraIndex = 0; cameraIndex < candidate.component.size(); ++cameraIndex) {
        const int sourceIndex = candidate.component.at(cameraIndex);
        SourceImage source = sources.at(sourceIndex);
        source.width = previews.at(sourceIndex).cols;
        source.height = previews.at(sourceIndex).rows;
        cv::Mat cameraK = candidate.cameras.at(cameraIndex).K();
        cameraK.convertTo(cameraK, CV_32F);
        const float cameraScale = static_cast<float>(std::max(candidate.cameraScale, 1.0e-6));
        cameraK.at<float>(0, 0) /= cameraScale;
        cameraK.at<float>(0, 2) /= cameraScale;
        cameraK.at<float>(1, 1) /= cameraScale;
        cameraK.at<float>(1, 2) /= cameraScale;
        cv::Mat rotation;
        candidate.cameras.at(cameraIndex).R.convertTo(rotation, CV_32F);
        focals.push_back((cameraK.at<float>(0, 0) + cameraK.at<float>(1, 1)) * 0.5);
        images.push_back(LayoutImage{source, cameraK, rotation, {},
            candidate.lens ? candidate.lens->offsets.at(cameraIndex) : cv::Mat{}});
    }

    std::sort(focals.begin(), focals.end());
    const float warperScale = static_cast<float>(focals.at(focals.size() / 2));
    RenderLayout layout;
    layout.images = std::move(images);
    layout.radial = candidate.lens ? candidate.lens->radial : 0.;
    layout.warperScale = warperScale;
    layout.warper = createWarperCreator(projection)->create(warperScale);

    std::int64_t minX = std::numeric_limits<std::int64_t>::max();
    std::int64_t minY = std::numeric_limits<std::int64_t>::max();
    std::int64_t maxX = std::numeric_limits<std::int64_t>::min();
    std::int64_t maxY = std::numeric_limits<std::int64_t>::min();
    for (LayoutImage& image : layout.images) {
        image.roi = layout.warper->warpRoi(cv::Size(image.source.width, image.source.height), image.cameraK, image.rotation);
        minX = std::min(minX, static_cast<std::int64_t>(image.roi.x));
        minY = std::min(minY, static_cast<std::int64_t>(image.roi.y));
        maxX = std::max(maxX, static_cast<std::int64_t>(image.roi.x) + image.roi.width);
        maxY = std::max(maxY, static_cast<std::int64_t>(image.roi.y) + image.roi.height);
    }
    const std::int64_t width = maxX - minX;
    const std::int64_t height = maxY - minY;
    if (width <= 0 || height <= 0 || width > std::numeric_limits<int>::max() || height > std::numeric_limits<int>::max()) {
        throw EngineError("Die Vorschau-Projektion ist zu groß.");
    }
    layout.originX = static_cast<int>(minX);
    layout.originY = static_cast<int>(minY);
    layout.width = static_cast<int>(width);
    layout.height = static_cast<int>(height);
    return layout;
}

std::vector<cv::DMatch> ratioMatches(const cv::Mat& queryDescriptors, const cv::Mat& trainDescriptors) {
    if (queryDescriptors.empty() || trainDescriptors.empty()) {
        return {};
    }
    cv::BFMatcher matcher(cv::NORM_L2);
    std::vector<std::vector<cv::DMatch>> candidates;
    matcher.knnMatch(queryDescriptors, trainDescriptors, candidates, 2);
    std::vector<cv::DMatch> matches;
    matches.reserve(candidates.size());
    for (const std::vector<cv::DMatch>& pair : candidates) {
        if (pair.size() == 2 && pair[0].distance < pair[1].distance * 0.72F) {
            matches.push_back(pair[0]);
        }
    }
    return matches;
}

std::vector<RejectedDetailImage> verifyDetailConnections(
    const RenderLayout& previewLayout,
    const std::vector<cv::Mat>& previews,
    std::atomic_bool& cancelRequested) {
    const int imageCount = static_cast<int>(previewLayout.images.size());
    if (imageCount < 3) {
        return {};
    }

    cv::Ptr<cv::SIFT> sift = cv::SIFT::create(2400);
    std::vector<std::vector<cv::KeyPoint>> keypoints(imageCount);
    std::vector<cv::Mat> descriptors(imageCount);
    for (int index = 0; index < imageCount; ++index) {
        throwIfCancelled(cancelRequested);
        const int sourceIndex = previewLayout.images.at(index).source.originalIndex;
        sift->detectAndCompute(previews.at(sourceIndex), cv::noArray(), keypoints.at(index), descriptors.at(index));
    }

    std::vector<std::set<int>> neighbors(imageCount);
    for (int first = 0; first < imageCount; ++first) {
        std::vector<std::pair<std::int64_t, int>> overlaps;
        for (int second = 0; second < imageCount; ++second) {
            if (first == second) {
                continue;
            }
            const cv::Rect intersection = previewLayout.images.at(first).roi & previewLayout.images.at(second).roi;
            if (!intersection.empty()) {
                overlaps.emplace_back(-static_cast<std::int64_t>(intersection.area()), second);
            }
            if (std::abs(previewLayout.images.at(first).source.originalIndex - previewLayout.images.at(second).source.originalIndex) == 1) {
                neighbors.at(first).insert(second);
            }
        }
        std::sort(overlaps.begin(), overlaps.end());
        for (int candidate = 0; candidate < std::min(4, static_cast<int>(overlaps.size())); ++candidate) {
            neighbors.at(first).insert(overlaps.at(candidate).second);
        }
    }

    std::vector<int> confirmed(imageCount, 0);
    std::vector<int> tested(imageCount, 0);
    for (int first = 0; first < imageCount; ++first) {
        for (const int second : neighbors.at(first)) {
            if (second <= first) {
                continue;
            }
            throwIfCancelled(cancelRequested);
            ++tested.at(first);
            ++tested.at(second);
            const std::vector<cv::DMatch> matches = ratioMatches(descriptors.at(first), descriptors.at(second));
            if (matches.size() < 20) {
                continue;
            }
            std::vector<cv::Point2f> firstPoints;
            std::vector<cv::Point2f> secondPoints;
            firstPoints.reserve(matches.size());
            secondPoints.reserve(matches.size());
            for (const cv::DMatch& match : matches) {
                firstPoints.push_back(keypoints.at(first).at(match.queryIdx).pt);
                secondPoints.push_back(keypoints.at(second).at(match.trainIdx).pt);
            }
            cv::Mat inlierMask;
            const cv::Mat homography = cv::findHomography(firstPoints, secondPoints, cv::RANSAC, 3.0, inlierMask, 2000, 0.995);
            const int inliers = homography.empty() ? 0 : cv::countNonZero(inlierMask);
            const double ratio = matches.empty() ? 0.0 : static_cast<double>(inliers) / matches.size();
            if (inliers >= 20 && ratio >= 0.22) {
                ++confirmed.at(first);
                ++confirmed.at(second);
            }
        }
    }

    std::vector<RejectedDetailImage> rejected;
    for (int index = 0; index < imageCount; ++index) {
        const int required = neighbors.at(index).size() >= 3 ? 2 : 1;
        if (confirmed.at(index) >= required) {
            continue;
        }
        const SourceImage& source = previewLayout.images.at(index).source;
        rejected.push_back(RejectedDetailImage{
            source.path,
            "Sicherheitspruefung fehlgeschlagen: " + std::to_string(confirmed.at(index))
                + " von " + std::to_string(tested.at(index)) + " belastbaren Nachbarverbindungen."});
    }
    return rejected;
}

BaseRegistration registerBaseLayer(
    const std::vector<SourceImage>& sources,
    const std::vector<cv::Mat>& previews,
    const RenderLayout& detailPreviewLayout) {
    std::vector<int> baseIndices;
    for (int index = 0; index < static_cast<int>(sources.size()); ++index) {
        if (!sources[index].isDetail) {
            baseIndices.push_back(index);
        }
    }
    if (baseIndices.empty()) {
        throw EngineError("Es fehlt eine Weitwinkel-Basis für die Lückenfüllung.");
    }

    cv::Ptr<cv::SIFT> sift = cv::SIFT::create(5000);
    BaseRegistration best;
    for (const int baseIndex : baseIndices) {
        std::vector<cv::KeyPoint> baseKeypoints;
        cv::Mat baseDescriptors;
        sift->detectAndCompute(previews.at(baseIndex), cv::noArray(), baseKeypoints, baseDescriptors);
        if (baseDescriptors.empty()) {
            continue;
        }

        std::vector<cv::Point2f> basePoints;
        std::vector<cv::Point2f> detailPoints;
        for (const LayoutImage& detailImage : detailPreviewLayout.images) {
            const cv::Mat& detailPreview = previews.at(detailImage.source.originalIndex);
            std::vector<cv::KeyPoint> detailKeypoints;
            cv::Mat detailDescriptors;
            sift->detectAndCompute(detailPreview, cv::noArray(), detailKeypoints, detailDescriptors);
            for (const cv::DMatch& match : ratioMatches(baseDescriptors, detailDescriptors)) {
                const cv::Point2f globalPoint = detailPreviewLayout.warper->warpPoint(
                    detailKeypoints.at(match.trainIdx).pt, detailImage.cameraK, detailImage.rotation);
                basePoints.push_back(baseKeypoints.at(match.queryIdx).pt);
                detailPoints.emplace_back(globalPoint.x - detailPreviewLayout.originX, globalPoint.y - detailPreviewLayout.originY);
            }
        }
        if (basePoints.size() < 12) {
            continue;
        }

        cv::Mat inlierMask;
        cv::Mat homography = cv::findHomography(basePoints, detailPoints, cv::RANSAC, 5.0, inlierMask, 2000, 0.995);
        if (homography.empty()) {
            continue;
        }
        const int inliers = cv::countNonZero(inlierMask);
        const double ratio = static_cast<double>(inliers) / basePoints.size();
        if (inliers >= 12 && (inliers > best.inliers || (inliers == best.inliers && ratio > best.inlierRatio))) {
            best.source = sources.at(baseIndex);
            best.homographyToDetailPreview = homography;
            best.inliers = inliers;
            best.inlierRatio = ratio;
        }
    }

    if (best.inliers < 12) {
        throw EngineError("Die Weitwinkel-Basis konnte nicht sicher am fertigen Tele-Raster registriert werden. Es wurden zu wenige eindeutige Kontrollpunkte gefunden.");
    }
    return best;
}

cv::Mat scaleAndTranslateBaseHomography(
    const BaseRegistration& registration,
    const cv::Mat& basePreview,
    const RenderLayout& detailPreviewLayout,
    const RenderLayout& detailFullLayout) {
    const double baseScaleX = static_cast<double>(registration.source.width) / basePreview.cols;
    const double baseScaleY = static_cast<double>(registration.source.height) / basePreview.rows;
    const double detailScale = static_cast<double>(detailFullLayout.warperScale) / detailPreviewLayout.warperScale;
    cv::Mat sourceScale = (cv::Mat_<double>(3, 3) << 1.0 / baseScaleX, 0.0, 0.0, 0.0, 1.0 / baseScaleY, 0.0, 0.0, 0.0, 1.0);
    cv::Mat targetScale = (cv::Mat_<double>(3, 3) << detailScale, 0.0, 0.0, 0.0, detailScale, 0.0, 0.0, 0.0, 1.0);
    cv::Mat translate = (cv::Mat_<double>(3, 3) << 1.0, 0.0, detailFullLayout.originX, 0.0, 1.0, detailFullLayout.originY, 0.0, 0.0, 1.0);
    return translate * targetScale * registration.homographyToDetailPreview * sourceScale;
}

cv::Mat createFeatherAlpha(const cv::Mat& mask, int featherPixels);

// Combine inverse projection, local correction and radial distortion in one
// resampling pass. Analysis and master must use the exact same camera model.
cv::Point warpDetail(const RenderLayout& layout, const LayoutImage& image, const cv::Mat& src,
                     cv::Mat& color, cv::Mat& mask) {
    cv::Mat mx, my;
    auto roi = layout.warper->buildMaps(src.size(), image.cameraK, image.rotation, mx, my);
    const float cx = image.cameraK.at<float>(0,2), cy = image.cameraK.at<float>(1,2);
    const auto& grid = image.offsets;
    const float sx = float(src.cols) / image.source.previewWidth;
    const float sy = float(src.rows) / image.source.previewHeight;
    const float edge = float(std::max(image.source.previewWidth, image.source.previewHeight));
    mask.create(mx.size(),CV_8U);
    cv::parallel_for_(cv::Range(0,mx.rows),[&](cv::Range rows) {
        for(int y=rows.start;y<rows.end;++y) {
            auto* xmap=mx.ptr<float>(y);
            auto* ymap=my.ptr<float>(y);
            auto* valid=mask.ptr<uchar>(y);
            for(int x=0;x<mx.cols;++x) {
                float dx=(xmap[x]-cx)/sx, dy=(ymap[x]-cy)/sy;
                if(!std::isfinite(dx) || !std::isfinite(dy) || std::abs(dx)>edge || std::abs(dy)>edge) {
                    xmap[x]=ymap[x]=0;
                    valid[x]=0;
                    continue;
                }
                if(!grid.empty()) {
                    float gx=std::clamp((dx/image.source.previewWidth+.5f)*(grid.cols-1),0.f,grid.cols-1.0001f);
                    float gy=std::clamp((dy/image.source.previewHeight+.5f)*(grid.rows-1),0.f,grid.rows-1.0001f);
                    auto a=grid.ptr<cv::Vec2f>(int(gy))+int(gx);
                    auto b=grid.ptr<cv::Vec2f>(int(gy)+1)+int(gx);
                    gx-=int(gx);
                    gy-=int(gy);
                    auto d=(a[0]*(1-gx)+a[1]*gx)*(1-gy)+(b[0]*(1-gx)+b[1]*gx)*gy;
                    dx+=d[0];
                    dy+=d[1];
                }
                float scale=2.f/(1.f+std::sqrt(std::max(0.f,1.f-4.f*float(layout.radial)*(dx*dx+dy*dy)/(edge*edge))));
                xmap[x]=cx+sx*dx*scale;
                ymap[x]=cy+sy*dy*scale;
                valid[x]=(xmap[x]>=1 && xmap[x]<src.cols-2 && ymap[x]>=1 && ymap[x]<src.rows-2)?255:0;
            }
        }
    });
    cv::remap(src,color,mx,my,cv::INTER_CUBIC,cv::BORDER_REFLECT);
    return roi.tl();
}

PreviewMosaic composeDetailMosaicPreview(const RenderLayout& previewLayout, const std::vector<cv::Mat>& previews) {
    constexpr std::uint64_t kMaximumPreviewPixels = 80000000ULL;
    if (static_cast<std::uint64_t>(previewLayout.width) * previewLayout.height > kMaximumPreviewPixels) {
        throw EngineError("Die Detail-Vorschau ist für die automatische Nachregistrierung zu groß.");
    }
    cv::Mat colorSum(previewLayout.height, previewLayout.width, CV_32FC3, cv::Scalar::all(0));
    cv::Mat weightSum(previewLayout.height, previewLayout.width, CV_32F, cv::Scalar::all(0));
    cv::Mat coverage(previewLayout.height, previewLayout.width, CV_8U, cv::Scalar::all(0));
    for (const LayoutImage& image : previewLayout.images) {
        cv::Mat warpedImage;
        cv::Mat warpedMask;
        const cv::Point corner = warpDetail(previewLayout, image, previews.at(image.source.originalIndex), warpedImage, warpedMask);
        if (warpedImage.empty() || warpedMask.empty()) {
            continue;
        }
        const cv::Rect worldRoi(corner, warpedImage.size());
        const cv::Rect canvasRoi = worldRoi & cv::Rect(previewLayout.originX, previewLayout.originY, previewLayout.width, previewLayout.height);
        if (canvasRoi.empty()) {
            continue;
        }
        const cv::Rect warpedRoi(canvasRoi.x - worldRoi.x, canvasRoi.y - worldRoi.y, canvasRoi.width, canvasRoi.height);
        cv::Mat color;
        warpedImage(warpedRoi).convertTo(color, CV_32FC3, 1.0 / 255.0);
        cv::Mat alpha;
        createFeatherAlpha(warpedMask(warpedRoi), 20).convertTo(alpha, CV_32F, 1.0 / 65535.0);
        std::array<cv::Mat, 3> alphaChannels{alpha, alpha, alpha};
        cv::Mat alpha3;
        cv::merge(alphaChannels.data(), 3, alpha3);
        cv::Mat weighted;
        cv::multiply(color, alpha3, weighted);
        const cv::Rect localRoi(canvasRoi.x - previewLayout.originX, canvasRoi.y - previewLayout.originY, canvasRoi.width, canvasRoi.height);
        colorSum(localRoi) += weighted;
        weightSum(localRoi) += alpha;
        cv::bitwise_or(coverage(localRoi), warpedMask(warpedRoi), coverage(localRoi));
    }

    cv::Mat mosaic(previewLayout.height, previewLayout.width, CV_8UC3, cv::Scalar::all(0));
    for (int row = 0; row < mosaic.rows; ++row) {
        const auto* sums = colorSum.ptr<cv::Vec3f>(row);
        const auto* weights = weightSum.ptr<float>(row);
        auto* target = mosaic.ptr<cv::Vec3b>(row);
        for (int column = 0; column < mosaic.cols; ++column) {
            if (weights[column] <= kWeightEpsilon) {
                continue;
            }
            const cv::Vec3f color = sums[column] * (1.0F / weights[column]);
            target[column] = cv::Vec3b(
                static_cast<unsigned char>(std::lround(std::clamp(color[0], 0.0F, 1.0F) * 255.0F)),
                static_cast<unsigned char>(std::lround(std::clamp(color[1], 0.0F, 1.0F) * 255.0F)),
                static_cast<unsigned char>(std::lround(std::clamp(color[2], 0.0F, 1.0F) * 255.0F)));
        }
    }
    return PreviewMosaic{mosaic, coverage};
}

cv::Rect largestCoveredRectangle(const cv::Mat& coverage) {
    if (coverage.empty() || coverage.type() != CV_8U) {
        throw EngineError("Die Vorschau-Abdeckung ist ungültig.");
    }

    cv::Mat closedCoverage;
    const cv::Mat closingKernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5));
    cv::erode(coverage, closedCoverage, closingKernel);
    cv::threshold(closedCoverage, closedCoverage, 0, 1, cv::THRESH_BINARY);

    const int minimumWidth = std::max(64, coverage.cols / 4);
    const int minimumHeight = std::max(64, coverage.rows / 4);
    std::vector<int> histogram(coverage.cols, 0);
    cv::Rect best;
    std::int64_t bestArea = 0;
    for (int row = 0; row < closedCoverage.rows; ++row) {
        const auto* values = closedCoverage.ptr<unsigned char>(row);
        for (int column = 0; column < closedCoverage.cols; ++column) {
            histogram[column] = values[column] == 0 ? 0 : histogram[column] + 1;
        }

        std::vector<int> stack;
        stack.reserve(coverage.cols + 1);
        for (int column = 0; column <= coverage.cols; ++column) {
            const int height = column == coverage.cols ? 0 : histogram[column];
            while (!stack.empty() && histogram[stack.back()] >= height) {
                const int top = stack.back();
                stack.pop_back();
                const int left = stack.empty() ? 0 : stack.back() + 1;
                const int width = column - left;
                if (width < minimumWidth || histogram[top] < minimumHeight) {
                    continue;
                }
                const std::int64_t area = static_cast<std::int64_t>(width) * histogram[top];
                if (area > bestArea) {
                    bestArea = area;
                    best = cv::Rect(left, row - histogram[top] + 1, width, histogram[top]);
                }
            }
            stack.push_back(column);
        }
    }

    if (best.empty()) {
        throw EngineError("Es konnte kein ausreichend großer, vollständig belegter Panorama-Ausschnitt bestimmt werden.");
    }

    constexpr int safetyMargin = 2;
    if (best.width > safetyMargin * 2 && best.height > safetyMargin * 2) {
        best.x += safetyMargin;
        best.y += safetyMargin;
        best.width -= safetyMargin * 2;
        best.height -= safetyMargin * 2;
    }
    return best;
}

RenderLayout cropLayoutToPreviewRect(
    const RenderLayout& fullLayout,
    const RenderLayout& previewLayout,
    const cv::Rect& previewCrop) {
    if (previewCrop.empty()
        || previewCrop.x < 0 || previewCrop.y < 0
        || previewCrop.br().x > previewLayout.width || previewCrop.br().y > previewLayout.height) {
        throw EngineError("Der automatische Panorama-Beschnitt liegt außerhalb der Vorschau.");
    }

    const double scaleX = static_cast<double>(fullLayout.width) / previewLayout.width;
    const double scaleY = static_cast<double>(fullLayout.height) / previewLayout.height;
    const int left = std::clamp(static_cast<int>(std::floor(previewCrop.x * scaleX)), 0, fullLayout.width - 1);
    const int top = std::clamp(static_cast<int>(std::floor(previewCrop.y * scaleY)), 0, fullLayout.height - 1);
    const int right = std::clamp(static_cast<int>(std::ceil(previewCrop.br().x * scaleX)), left + 1, fullLayout.width);
    const int bottom = std::clamp(static_cast<int>(std::ceil(previewCrop.br().y * scaleY)), top + 1, fullLayout.height);

    RenderLayout cropped = fullLayout;
    cropped.originX += left;
    cropped.originY += top;
    cropped.width = right - left;
    cropped.height = bottom - top;
    return cropped;
}

void applyBlendGain(cv::Mat& image, const cv::Mat& gainField) {
    if (image.empty() || image.type() != CV_16UC3 || gainField.empty()) {
        return;
    }

    cv::Mat resizedGain;
    if (gainField.size() == image.size()) {
        resizedGain = gainField;
    } else {
        cv::resize(gainField, resizedGain, image.size(), 0.0, 0.0, cv::INTER_LINEAR);
    }
    resizedGain.convertTo(resizedGain, CV_MAKETYPE(CV_32F, resizedGain.channels()));
    if (resizedGain.channels() == 1) {
        const std::array<cv::Mat, 3> channels{resizedGain, resizedGain, resizedGain};
        cv::merge(channels.data(), 3, resizedGain);
    }
    if (resizedGain.type() != CV_32FC3) {
        return;
    }
    cv::min(resizedGain, cv::Scalar::all(1.35), resizedGain);
    cv::max(resizedGain, cv::Scalar::all(0.70), resizedGain);
    cv::Mat imageFloat;
    image.convertTo(imageFloat, CV_32FC3);
    cv::Mat adjusted;
    cv::multiply(imageFloat, resizedGain, adjusted);
    adjusted.convertTo(image, CV_16UC3);
}

BlendPreparation prepareDetailBlending(
    const RenderLayout& previewLayout,
    const std::vector<cv::Mat>& previews,
    const std::size_t sourceCount,
    const fs::path& seamDirectory,
    const int fullResolutionFeatherPixels,
    RenderLayout& full,
    std::vector<std::string>& warnings,
    const ProgressCallback& progress,
    std::atomic_bool& cancelRequested) {
    std::error_code directoryError;
    fs::create_directories(seamDirectory, directoryError);
    if (directoryError) {
        throw EngineError("Der Arbeitsordner für Nahtmasken konnte nicht erstellt werden: " + directoryError.message());
    }

    constexpr std::uint64_t kMaximumSeamPixels = 16000000ULL;
    std::uint64_t projectedPixels = 0;
    for (const LayoutImage& image : previewLayout.images) {
        projectedPixels += static_cast<std::uint64_t>(std::max(1, image.roi.width)) * std::max(1, image.roi.height);
    }
    const double seamScale = projectedPixels > kMaximumSeamPixels
        ? std::sqrt(static_cast<double>(kMaximumSeamPixels) / projectedPixels)
        : 1.0;

    std::vector<cv::UMat> seamImages;
    std::vector<cv::UMat> seamMasks;
    std::vector<cv::Point> seamCorners;
    std::vector<cv::Point> originalCorners;
    std::vector<cv::Size> originalSizes;
    std::vector<int> sourceIndices;
    seamImages.reserve(previewLayout.images.size());
    seamMasks.reserve(previewLayout.images.size());
    seamCorners.reserve(previewLayout.images.size());
    originalCorners.reserve(previewLayout.images.size());
    originalSizes.reserve(previewLayout.images.size());
    sourceIndices.reserve(previewLayout.images.size());

    for (const LayoutImage& image : previewLayout.images) {
        throwIfCancelled(cancelRequested);
        cv::Mat warpedImage;
        cv::Mat warpedMask;
        const cv::Point corner = warpDetail(previewLayout, image, previews.at(image.source.originalIndex), warpedImage, warpedMask);
        if (warpedImage.empty() || warpedMask.empty()) {
            throw EngineError("Eine Detailvorschau konnte nicht für die Nahtsuche projiziert werden.");
        }

        const cv::Size originalSize = warpedImage.size();
        cv::Mat seamImage;
        cv::Mat seamMask;
        if (seamScale < 0.999) {
            const cv::Size seamSize(
                std::max(1, static_cast<int>(std::lround(warpedImage.cols * seamScale))),
                std::max(1, static_cast<int>(std::lround(warpedImage.rows * seamScale))));
            cv::resize(warpedImage, seamImage, seamSize, 0.0, 0.0, cv::INTER_AREA);
            cv::resize(warpedMask, seamMask, seamSize, 0.0, 0.0, cv::INTER_NEAREST);
        } else {
            seamImage = std::move(warpedImage);
            seamMask = std::move(warpedMask);
        }

        cv::UMat seamImageUmat;
        seamImage.copyTo(seamImageUmat);
        cv::UMat seamMaskUmat;
        seamMask.copyTo(seamMaskUmat);
        seamImages.push_back(std::move(seamImageUmat));
        seamMasks.push_back(std::move(seamMaskUmat));
        seamCorners.emplace_back(
            static_cast<int>(std::lround(corner.x * seamScale)),
            static_cast<int>(std::lround(corner.y * seamScale)));
        originalCorners.push_back(corner);
        originalSizes.push_back(originalSize);
        sourceIndices.push_back(image.source.originalIndex);
    }

    if(previewLayout.images.front().source.balance.enabled) {
        std::vector<RawBalance> settings;
        for(auto& image:previewLayout.images) settings.push_back(image.source.balance);
        auto stats=balanceOverlaps(seamImages,seamMasks,seamCorners,settings,cancelRequested);
        for(size_t i=0;i<settings.size();++i)
            full.images.at(i).source.balance=settings[i];
        std::ostringstream details;
        details<<"Belichtungsabgleich: "<<stats.pairs<<" Bildpaare, Median der Abweichung "
               <<std::fixed<<std::setprecision(3)<<stats.before<<" auf "<<stats.after
               <<" EV, P90 "<<stats.p90<<" EV. "<<stats.clippedAvoided
               <<" überstrahlte Vorschaupixel mit Alternativaufnahme.";
        report(progress,"Belichtung",details.str());
        warnings.push_back(details.str());
        if(!stats.pairs || stats.p90>.25)
            warnings.push_back("Starke Belichtungsunterschiede bleiben möglich. Helle Bereiche prüfen.");
    }

    std::vector<cv::UMat> originalSeamMasks;
    originalSeamMasks.reserve(seamMasks.size());
    for (const cv::UMat& mask : seamMasks) {
        cv::UMat copy;
        mask.copyTo(copy);
        originalSeamMasks.push_back(std::move(copy));
    }

    report(progress, "Belichtung", "Farbabgleich der überlappenden RAW-Vorschauen");
    BlendPreparation preparation;
    preparation.parameters.resize(sourceCount);
    // Compare each observation to a single, centre-weighted reference in
    // panorama space. Work is linear in the number of projected pixels.
    cv::Rect bounds;
    for (size_t i=0; i<seamImages.size(); ++i)
        bounds |= cv::Rect(seamCorners[i],seamImages[i].size());
    cv::Mat reference = cv::Mat::zeros(bounds.size(),CV_32FC4);
    for (size_t i=0; i<seamImages.size(); ++i) {
        throwIfCancelled(cancelRequested);
        auto pixels=seamImages[i].getMat(cv::ACCESS_READ);
        auto valid=seamMasks[i].getMat(cv::ACCESS_READ);
        auto offset=seamCorners[i]-bounds.tl();
        for(int y=0; y<pixels.rows; ++y) {
            auto* dst=reference.ptr<cv::Vec4f>(y+offset.y)+offset.x;
            auto* src=pixels.ptr<cv::Vec3b>(y);
            auto* mask=valid.ptr<uchar>(y);
            float dy=(2.f*y+1)/pixels.rows-1.f;
            for(int x=0; x<pixels.cols; ++x) if(mask[x]) {
                float dx=(2.f*x+1)/pixels.cols-1.f;
                float w=.05f+(1-dx*dx)*(1-dy*dy);
                dst[x]+=cv::Vec4f(src[x][0],src[x][1],src[x][2],1)*w;
            }
        }
    }
    for (size_t i=0; i<seamImages.size(); ++i) {
        throwIfCancelled(cancelRequested);
        auto pixels=seamImages[i].getMat(cv::ACCESS_RW);
        auto valid=seamMasks[i].getMat(cv::ACCESS_READ);
        auto offset=seamCorners[i]-bounds.tl();
        cv::Mat ratios=cv::Mat::zeros(pixels.size(),CV_32FC4);
        for(int y=0; y<pixels.rows; ++y) {
            auto* ref=reference.ptr<cv::Vec4f>(y+offset.y)+offset.x;
            auto* src=pixels.ptr<cv::Vec3b>(y);
            auto* mask=valid.ptr<uchar>(y);
            auto* row=ratios.ptr<cv::Vec4f>(y);
            for(int x=0; x<pixels.cols; ++x) if(mask[x]) {
                float w=ref[x][3];
                float luma=float(src[x][0]+2*src[x][1]+src[x][2])*.25f;
                float mean=(ref[x][0]+2*ref[x][1]+ref[x][2])/(4*w);
                // Reject moving objects, saturated highlights and noisy shadows.
                if (luma<6 || luma>247 || std::abs(luma-mean)>.38f*luma) continue;
                float common=(mean+4)/(luma+4);
                for(int c=0;c<3;++c) {
                    float ratio=(ref[x][c]/w+4)/(src[x][c]+4);
                    row[x][c]=std::clamp(.65f*common+.35f*ratio,.75f,1.32f);
                }
                row[x][3]=1;
            }
        }
        cv::Mat small;
        cv::resize(ratios,small,{std::max(1,pixels.cols/8),std::max(1,pixels.rows/8)},0,0,cv::INTER_AREA);
        cv::GaussianBlur(small,small,{},1.15);
        auto& gains=preparation.parameters.at(sourceIndices[i]).gainField;
        gains.create(small.size(),CV_32FC3);
        for(int y=0;y<small.rows;++y) for(int x=0;x<small.cols;++x) {
            auto v=small.at<cv::Vec4f>(y,x);
            for(int c=0;c<3;++c) gains.at<cv::Vec3f>(y,x)[c]=(v[c]+.006f)/(v[3]+.006f);
        }
        cv::Mat fullGain;
        cv::resize(gains,fullGain,pixels.size());
        cv::multiply(pixels,fullGain,pixels,1.,CV_8U);
    }
    reference.release();

    for (cv::UMat& image : seamImages) {
        cv::UMat floatImage;
        image.convertTo(floatImage, CV_32FC3);
        image = std::move(floatImage);
    }

    const cv::Rect scaledCanvas(
        static_cast<int>(std::lround(previewLayout.originX * seamScale)),
        static_cast<int>(std::lround(previewLayout.originY * seamScale)),
        std::max(1, static_cast<int>(std::lround(previewLayout.width * seamScale))),
        std::max(1, static_cast<int>(std::lround(previewLayout.height * seamScale))));
    const auto coverageForMasks = [&](const std::vector<cv::UMat>& masks) {
        cv::Mat coverage(scaledCanvas.height, scaledCanvas.width, CV_8U, cv::Scalar::all(0));
        for (std::size_t index = 0; index < masks.size(); ++index) {
            cv::Mat mask;
            masks.at(index).copyTo(mask);
            const cv::Rect worldRoi(seamCorners.at(index), mask.size());
            const cv::Rect canvasRoi = worldRoi & scaledCanvas;
            if (canvasRoi.empty()) {
                continue;
            }
            const cv::Rect sourceRoi(canvasRoi.x - worldRoi.x, canvasRoi.y - worldRoi.y, canvasRoi.width, canvasRoi.height);
            const cv::Rect localRoi(canvasRoi.x - scaledCanvas.x, canvasRoi.y - scaledCanvas.y, canvasRoi.width, canvasRoi.height);
            cv::bitwise_or(coverage(localRoi), mask(sourceRoi), coverage(localRoi));
        }
        return coverage;
    };
    const cv::Mat sourceCoverage = coverageForMasks(originalSeamMasks);
    const auto restoreOriginalMasks = [&]() {
        seamMasks.clear();
        seamMasks.reserve(originalSeamMasks.size());
        for (const cv::UMat& mask : originalSeamMasks) {
            cv::UMat copy;
            mask.copyTo(copy);
            seamMasks.push_back(std::move(copy));
        }
    };
    const auto preservesCoverage = [&]() {
        const cv::Mat seamCoverage = coverageForMasks(seamMasks);
        cv::Mat missing;
        cv::bitwise_and(sourceCoverage, ~seamCoverage, missing);
        return cv::countNonZero(missing) == 0;
    };

    // Cache only the expensive graph cuts. Fingerprint actual projected pixels,
    // support masks and world coordinates, so editing any input invalidates it.
    const auto cachePath=QString::fromStdWString((seamDirectory/"graph-v1.cache").wstring());
    QCryptographicHash fingerprint(QCryptographicHash::Sha256);
    QByteArray packed;
    size_t projectedSeamBytes=0;
    for(const auto& mask:seamMasks) projectedSeamBytes+=mask.total();
    for(size_t i=0;i<seamMasks.size();++i) {
        const int shape[]={seamCorners[i].x,seamCorners[i].y,seamImages[i].cols,seamImages[i].rows};
        fingerprint.addData(QByteArrayView(reinterpret_cast<const char*>(shape),sizeof(shape)));
        for(const auto* input:{&seamImages[i],&seamMasks[i]}) {
            auto m=input->getMat(cv::ACCESS_READ);
            for(int y=0;y<m.rows;++y)
                fingerprint.addData(QByteArrayView(reinterpret_cast<const char*>(m.ptr(y)),m.cols*m.elemSize()));
        }
    }
    const auto key=fingerprint.result();
    auto loadMasks=[&] {
        QFile file(cachePath);
        if(!file.open(QIODevice::ReadOnly) || file.size()!=64+qint64(projectedSeamBytes) || file.read(32)!=key)
            return false;
        const auto digest=file.read(32);
        packed=file.readAll();
        if(packed.size()!=qint64(projectedSeamBytes) ||
           QCryptographicHash::hash(packed,QCryptographicHash::Sha256)!=digest) return false;
        qsizetype offset=0;
        for(auto& mask:seamMasks) {
            cv::Mat(mask.size(),CV_8U,packed.data()+offset).copyTo(mask);
            offset+=mask.total();
        }
        return true;
    };
    if(loadMasks() && preservesCoverage()) {
        report(progress,"Nahtsuche","Identische Projektion, geprüfte Nahtmasken wiederverwendet");
    } else {
        restoreOriginalMasks();
        try {
            throwIfCancelled(cancelRequested);
            report(progress, "Nahtsuche", "Optimale Übergänge entlang der Bildkonturen");
            // Preserve the original pair order for every mask. Only pairs with
            // disjoint inputs can mutate their masks in the same round.
            using Pair=std::pair<int,int>;
            std::vector<std::vector<Pair>> rounds;
            std::vector<int> next(seamImages.size());
            for(int i=0;i<int(next.size());++i) for(int j=i+1;j<int(next.size());++j) {
                cv::Rect a(seamCorners[i],seamImages[i].size()), b(seamCorners[j],seamImages[j].size());
                if ((a & b).empty()) continue;
                int round=std::max(next[i],next[j]);
                if (round>=int(rounds.size())) rounds.resize(round+1);
                rounds[round].emplace_back(i,j);
                next[i]=next[j]=round+1;
            }
            for(int step=0;step<int(rounds.size());++step) {
                throwIfCancelled(cancelRequested);
                const auto& pairs=rounds[step];
                report(progress,"Nahtsuche","Bildübergänge optimieren",step+1,int(rounds.size()));
                // Bound simultaneous graph allocations, even on many-core systems.
                const int limit=std::clamp(8000000/std::max(1,int(seamImages.front().total())),1,6);
                cv::parallel_for_(cv::Range(0,int(pairs.size())),[&](cv::Range range) {
                    for(int k=range.start;k<range.end;++k) {
                        auto [i,j]=pairs[k];
                        const cv::Rect a(seamCorners[i],seamImages[i].size()), b(seamCorners[j],seamImages[j].size());
                        auto overlap=a & b;
                        cv::Mat common;
                        cv::bitwise_and(seamMasks[i](overlap-a.tl()),seamMasks[j](overlap-b.tl()),common);
                        if(!cv::countNonZero(common)) continue;
                        std::vector<cv::UMat> masks{seamMasks[i],seamMasks[j]};
                        cv::detail::GraphCutSeamFinder finder("COST_COLOR_GRAD");
                        finder.find({seamImages[i],seamImages[j]},{seamCorners[i],seamCorners[j]},masks);
                        seamMasks[i]=masks[0];
                        seamMasks[j]=masks[1];
                    }
                },limit);
            }
            if (preservesCoverage()) {
                packed.clear();
                packed.reserve(projectedSeamBytes);
                for(const auto& mask:seamMasks) {
                    auto m=mask.getMat(cv::ACCESS_READ);
                    for(int y=0;y<m.rows;++y) packed.append(reinterpret_cast<const char*>(m.ptr(y)),m.cols);
                }
                QSaveFile file(cachePath);
                if(file.open(QIODevice::WriteOnly) && file.write(key)==32 &&
                   file.write(QCryptographicHash::hash(packed,QCryptographicHash::Sha256))==32 &&
                   file.write(packed)==packed.size()) file.commit();
            } else {
                restoreOriginalMasks();
            }
        } catch (const cv::Exception&) {
            restoreOriginalMasks();
            report(progress,"Nahtsuche","Ersatzverfahren mit überlappenden Masken");
        }
    }
    report(progress, "Nahtsuche", "Nahtmasken speichern");
    cv::Mat previewColorSum(previewLayout.height, previewLayout.width, CV_32FC3, cv::Scalar::all(0));
    cv::Mat previewWeightSum(previewLayout.height, previewLayout.width, CV_32F, cv::Scalar::all(0));
    for (std::size_t index = 0; index < seamImages.size(); ++index) {
        throwIfCancelled(cancelRequested);
        cv::Mat seamImage;
        cv::Mat seamMask;
        seamImages.at(index).copyTo(seamImage);
        seamMasks.at(index).copyTo(seamMask);
        seamImage.convertTo(seamImage, CV_8UC3);

        cv::Mat fullPreviewImage;
        cv::Mat fullPreviewMask;
        cv::resize(seamImage, fullPreviewImage, originalSizes.at(index), 0.0, 0.0, cv::INTER_LINEAR);
        cv::resize(seamMask, fullPreviewMask, originalSizes.at(index), 0.0, 0.0, cv::INTER_NEAREST);
        const cv::Mat seamSafetyKernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3));
        cv::morphologyEx(fullPreviewMask, fullPreviewMask, cv::MORPH_CLOSE, seamSafetyKernel);
        cv::dilate(fullPreviewMask, fullPreviewMask, seamSafetyKernel, {-1,-1}, 4);
        const fs::path maskPath = seamDirectory / ("seam_" + std::to_string(sourceIndices.at(index)) + ".png");
        if (!cv::imwrite(pathString(maskPath), fullPreviewMask)) {
            throw EngineError("Eine Nahtmaske konnte nicht gespeichert werden: " + pathString(maskPath));
        }
        preparation.parameters.at(sourceIndices.at(index)).seamMaskPath = maskPath;

        const cv::Rect worldRoi(originalCorners.at(index), fullPreviewImage.size());
        const cv::Rect canvasRoi = worldRoi & cv::Rect(previewLayout.originX, previewLayout.originY, previewLayout.width, previewLayout.height);
        if (canvasRoi.empty()) {
            continue;
        }
        const cv::Rect sourceRoi(canvasRoi.x - worldRoi.x, canvasRoi.y - worldRoi.y, canvasRoi.width, canvasRoi.height);
        const cv::Rect localRoi(canvasRoi.x - previewLayout.originX, canvasRoi.y - previewLayout.originY, canvasRoi.width, canvasRoi.height);

        const double sourceScaleX = static_cast<double>(fullPreviewImage.cols) / std::max(1, previewLayout.images.at(index).source.width);
        const double sourceScaleY = static_cast<double>(fullPreviewImage.rows) / std::max(1, previewLayout.images.at(index).source.height);
        const int previewFeatherPixels = std::max(1, static_cast<int>(std::lround(fullResolutionFeatherPixels * std::min(sourceScaleX, sourceScaleY))));
        cv::Mat alpha;
        createFeatherAlpha(fullPreviewMask(sourceRoi), previewFeatherPixels).convertTo(alpha, CV_32F, 1.0 / 65535.0);
        std::array<cv::Mat, 3> alphaChannels{alpha, alpha, alpha};
        cv::Mat alpha3;
        cv::merge(alphaChannels.data(), 3, alpha3);
        cv::Mat color;
        fullPreviewImage(sourceRoi).convertTo(color, CV_32FC3, 1.0 / 255.0);
        cv::Mat weighted;
        cv::multiply(color, alpha3, weighted);
        previewColorSum(localRoi) += weighted;
        previewWeightSum(localRoi) += alpha;
    }

    preparation.preview = cv::Mat(previewLayout.height, previewLayout.width, CV_8UC3, cv::Scalar::all(0));
    for (int row = 0; row < preparation.preview.rows; ++row) {
        const auto* sums = previewColorSum.ptr<cv::Vec3f>(row);
        const auto* weights = previewWeightSum.ptr<float>(row);
        auto* target = preparation.preview.ptr<cv::Vec3b>(row);
        for (int column = 0; column < preparation.preview.cols; ++column) {
            if (weights[column] <= kWeightEpsilon) {
                continue;
            }
            const cv::Vec3f color = sums[column] * (1.0F / weights[column]);
            target[column] = cv::Vec3b(
                static_cast<unsigned char>(std::lround(std::clamp(color[0], 0.0F, 1.0F) * 255.0F)),
                static_cast<unsigned char>(std::lround(std::clamp(color[1], 0.0F, 1.0F) * 255.0F)),
                static_cast<unsigned char>(std::lround(std::clamp(color[2], 0.0F, 1.0F) * 255.0F)));
        }
    }
    return preparation;
}

std::vector<BaseRegistration> registerUnmatchedDetails(
    const std::vector<SourceImage>& sources,
    const std::vector<cv::Mat>& previews,
    const std::vector<int>& connectedSourceIndices,
    const std::set<int>& excludedSourceIndices,
    const cv::Mat& detailMosaic) {
    std::set<int> connected(connectedSourceIndices.begin(), connectedSourceIndices.end());
    cv::Ptr<cv::SIFT> sift = cv::SIFT::create(5000);
    std::vector<cv::KeyPoint> mosaicKeypoints;
    cv::Mat mosaicDescriptors;
    sift->detectAndCompute(detailMosaic, cv::noArray(), mosaicKeypoints, mosaicDescriptors);
    std::vector<BaseRegistration> recovered;
    for (int sourceIndex = 0; sourceIndex < static_cast<int>(sources.size()); ++sourceIndex) {
        if (!sources[sourceIndex].isDetail || connected.contains(sourceIndex) || excludedSourceIndices.contains(sourceIndex)) {
            continue;
        }
        std::vector<cv::KeyPoint> imageKeypoints;
        cv::Mat imageDescriptors;
        sift->detectAndCompute(previews.at(sourceIndex), cv::noArray(), imageKeypoints, imageDescriptors);
        const std::vector<cv::DMatch> matches = ratioMatches(imageDescriptors, mosaicDescriptors);
        if (matches.size() < 18) {
            continue;
        }
        std::vector<cv::Point2f> imagePoints;
        std::vector<cv::Point2f> mosaicPoints;
        imagePoints.reserve(matches.size());
        mosaicPoints.reserve(matches.size());
        for (const cv::DMatch& match : matches) {
            imagePoints.push_back(imageKeypoints.at(match.queryIdx).pt);
            mosaicPoints.push_back(mosaicKeypoints.at(match.trainIdx).pt);
        }
        cv::Mat inlierMask;
        cv::Mat homography = cv::findHomography(imagePoints, mosaicPoints, cv::RANSAC, 3.5, inlierMask, 2000, 0.995);
        const int inliers = homography.empty() ? 0 : cv::countNonZero(inlierMask);
        const double inlierRatio = matches.empty() ? 0.0 : static_cast<double>(inliers) / matches.size();
        if (inliers >= 18 && inlierRatio >= 0.18) {
            recovered.push_back(BaseRegistration{sources.at(sourceIndex), homography, inliers, inlierRatio});
        }
    }
    return recovered;
}

cv::Mat createFeatherAlpha(const cv::Mat& mask, const int featherPixels) {
    cv::Mat distances;
    cv::distanceTransform(mask, distances, cv::DIST_L2, 3);
    const float denominator = static_cast<float>(std::max(1, featherPixels));
    cv::threshold(distances, distances, denominator, denominator, cv::THRESH_TRUNC);
    distances *= 1.0F / denominator;
    cv::Mat alpha;
    distances.convertTo(alpha, CV_16U, 65535.0);
    return alpha;
}

std::string contributionName(const bool detail, const int sourceIndex, const int localX, const int localY) {
    std::ostringstream stream;
    stream << (detail ? 'd' : 'b') << '_' << std::setw(5) << std::setfill('0') << sourceIndex << '_'
           << std::setw(5) << std::setfill('0') << localX << '_' << std::setw(5) << std::setfill('0') << localY << ".tile";
    return stream.str();
}

void writeWarpedContributions(
    const cv::Mat& warpedImage,
    const cv::Mat& warpedMask,
    const cv::Rect& warpedRoi,
    const bool isDetail,
    const int sourceIndex,
    const RenderLayout& layout,
    const PanoramaProject& project,
    const fs::path& contributionRoot,
    std::atomic_bool& cancelRequested) {
    if (warpedImage.empty() || warpedMask.empty() || warpedImage.type() != CV_16UC3 || warpedMask.type() != CV_8U) {
        throw EngineError("Eine projizierte Arbeitskachel ist ungültig.");
    }
    cv::Mat alpha = createFeatherAlpha(warpedMask, isDetail ? 36 : project.settings.featherPixels);
    if (isDetail) {
        // Keep a safety margin while favouring a single source for fine textures.
        cv::Mat squared;
        cv::multiply(alpha,alpha,squared,1./65535.);
        cv::multiply(squared,squared,alpha,1./65535.);
        alpha.setTo(1,(warpedMask!=0) & (alpha==0));
    }
    const int tileSize = project.settings.tileSize;
    const int startTileX = std::max(0, (warpedRoi.x - layout.originX - kHalo) / tileSize);
    const int startTileY = std::max(0, (warpedRoi.y - layout.originY - kHalo) / tileSize);
    const int endTileX = std::min((layout.width - 1) / tileSize, (warpedRoi.br().x - 1 - layout.originX + kHalo) / tileSize);
    const int endTileY = std::min((layout.height - 1) / tileSize, (warpedRoi.br().y - 1 - layout.originY + kHalo) / tileSize);

    for (int tileY = startTileY; tileY <= endTileY; ++tileY) {
        for (int tileX = startTileX; tileX <= endTileX; ++tileX) {
            throwIfCancelled(cancelRequested);
            const cv::Rect targetTile(
                layout.originX + tileX * tileSize - kHalo,
                layout.originY + tileY * tileSize - kHalo,
                std::min(tileSize, layout.width - tileX * tileSize) + 2*kHalo,
                std::min(tileSize, layout.height - tileY * tileSize) + 2*kHalo);
            const cv::Rect intersection = warpedRoi & targetTile;
            if (intersection.empty()) {
                continue;
            }
            const cv::Rect sourceRect(intersection.x - warpedRoi.x, intersection.y - warpedRoi.y, intersection.width, intersection.height);
            if (!cv::countNonZero(alpha(sourceRect))) continue;
            std::vector<cv::Mat> channels;
            cv::split(warpedImage(sourceRect), channels);
            channels.push_back(alpha(sourceRect));
            cv::Mat contribution;
            cv::merge(channels, contribution);

            const fs::path tileDirectory = contributionRoot / ("tile_" + std::to_string(tileX) + "_" + std::to_string(tileY));
            std::error_code error;
            fs::create_directories(tileDirectory, error);
            if (error) {
                throw EngineError("Arbeitskachel konnte nicht erstellt werden: " + error.message());
            }
            const int localX = intersection.x - targetTile.x;
            const int localY = intersection.y - targetTile.y;
            const fs::path contributionPath = tileDirectory / contributionName(isDetail, sourceIndex, localX, localY);
            // The fourth channel is a weight, never a premultiplied TIFF alpha.
            std::ofstream file(contributionPath, std::ios::binary);
            const int shape[] = {contribution.cols, contribution.rows};
            file.write(reinterpret_cast<const char*>(shape), sizeof(shape));
            file.write(reinterpret_cast<const char*>(contribution.data), contribution.total()*contribution.elemSize());
            file.close();
            if (!file) {
                throw EngineError("Arbeitskachel konnte nicht geschrieben werden: " + pathString(contributionPath));
            }
        }
    }
}

void writeContributionsForImage(
    const LayoutImage& image,
    const BlendParameter& blend,
    const cv::Mat& fullImage,
    const RenderLayout& layout,
    const PanoramaProject& project,
    const fs::path& contributionRoot,
    MemoryBudgetTracker& memoryTracker,
    std::atomic_bool& cancelRequested) {
    throwIfCancelled(cancelRequested);
    validateFullResolutionImage(fullImage, image.source);

    cv::Mat warpedImage, warpedMask;
    const auto corner = warpDetail(layout, image, fullImage, warpedImage, warpedMask);
    memoryTracker.observeTransient(warpedImage.total() * 32ULL);
    cv::Mat gain = blend.gainField;
    if (project.settings.exportDng && !gain.empty()) {
        // Exposure ratios were estimated on display-encoded analysis images.
        cv::Mat linearGain;
        cv::pow(gain,2.2,linearGain);
        gain=linearGain;
    }
    applyBlendGain(warpedImage, gain);
    if (!blend.seamMaskPath.empty()) {
        cv::Mat seam = cv::imread(pathString(blend.seamMaskPath), cv::IMREAD_GRAYSCALE);
        if (seam.empty()) throw EngineError("Nahtmaske fehlt.");
        cv::resize(seam, seam, warpedMask.size(), 0, 0, cv::INTER_NEAREST);
        cv::bitwise_and(warpedMask, seam, warpedMask);
    }
    writeWarpedContributions(
        warpedImage,
        warpedMask,
        cv::Rect(corner, warpedImage.size()),
        image.source.isDetail,
        image.source.originalIndex,
        layout,
        project,
        contributionRoot,
        cancelRequested);
}

void writeHomographyContribution(
    const BaseRegistration& registration,
    const cv::Mat& homographyToDetail,
    const RenderLayout& detailLayout,
    const PanoramaProject& project,
    const fs::path& contributionRoot,
    MemoryBudgetTracker& memoryTracker,
    std::atomic_bool& cancelRequested,
    const bool isDetail) {
    throwIfCancelled(cancelRequested);
    cv::Mat fullImage = RawDecoder::decodeFull(registration.source, project.settings.exportDng);
    validateFullResolutionImage(fullImage, registration.source);

    const std::vector<cv::Point2f> sourceCorners{
        {0.0F, 0.0F},
        {static_cast<float>(fullImage.cols), 0.0F},
        {static_cast<float>(fullImage.cols), static_cast<float>(fullImage.rows)},
        {0.0F, static_cast<float>(fullImage.rows)},
    };
    std::vector<cv::Point2f> projectedCorners;
    cv::perspectiveTransform(sourceCorners, projectedCorners, homographyToDetail);
    const auto [minimumX, maximumX] = std::minmax_element(projectedCorners.begin(), projectedCorners.end(), [](const cv::Point2f& left, const cv::Point2f& right) {
        return left.x < right.x;
    });
    const auto [minimumY, maximumY] = std::minmax_element(projectedCorners.begin(), projectedCorners.end(), [](const cv::Point2f& left, const cv::Point2f& right) {
        return left.y < right.y;
    });
    cv::Rect targetRoi(
        static_cast<int>(std::floor(minimumX->x)),
        static_cast<int>(std::floor(minimumY->y)),
        static_cast<int>(std::ceil(maximumX->x - minimumX->x)),
        static_cast<int>(std::ceil(maximumY->y - minimumY->y)));
    targetRoi &= cv::Rect(detailLayout.originX, detailLayout.originY, detailLayout.width, detailLayout.height);
    if (targetRoi.empty()) {
        throw EngineError("Ein registriertes Bild liegt außerhalb des Tele-Panoramas.");
    }
    if (static_cast<std::uint64_t>(targetRoi.width) * targetRoi.height > 350000000ULL) {
        throw EngineError("Eine homographische Projektion wäre zu groß. Die Registrierung wurde verworfen.");
    }

    cv::Mat localTransform = (cv::Mat_<double>(3, 3) << 1.0, 0.0, -targetRoi.x, 0.0, 1.0, -targetRoi.y, 0.0, 0.0, 1.0) * homographyToDetail;
    cv::Mat warpedImage;
    cv::Mat sourceMask(fullImage.size(), CV_8U, cv::Scalar::all(255));
    cv::Mat warpedMask;
    cv::warpPerspective(fullImage, warpedImage, localTransform, targetRoi.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT);
    cv::warpPerspective(sourceMask, warpedMask, localTransform, targetRoi.size(), cv::INTER_NEAREST, cv::BORDER_CONSTANT);
    memoryTracker.observeTransient(
        static_cast<std::uint64_t>(fullImage.total()) * fullImage.elemSize()
        + static_cast<std::uint64_t>(warpedImage.total()) * warpedImage.elemSize()
        + static_cast<std::uint64_t>(warpedMask.total()) * warpedMask.elemSize());
    writeWarpedContributions(
        warpedImage,
        warpedMask,
        targetRoi,
        isDetail,
        registration.source.originalIndex,
        detailLayout,
        project,
        contributionRoot,
        cancelRequested);
}

std::optional<Contribution> parseContribution(const fs::path& path) {
    static const std::regex namePattern(R"(([bd])_([0-9]+)_([0-9]+)_([0-9]+)\.tile)", std::regex::icase);
    std::smatch match;
    const std::string name = path.filename().string();
    if (!std::regex_match(name, match, namePattern)) {
        return std::nullopt;
    }
    Contribution contribution;
    contribution.path = path;
    contribution.detail = match[1].str() == "d" || match[1].str() == "D";
    contribution.localX = std::stoi(match[3].str());
    contribution.localY = std::stoi(match[4].str());
    return contribution;
}

std::vector<Contribution> contributionsForTile(const fs::path& directory) {
    std::vector<Contribution> contributions;
    std::error_code error;
    if (!fs::exists(directory)) {
        return contributions;
    }
    for (const fs::directory_entry& entry : fs::directory_iterator(directory, error)) {
        if (error) {
            throw EngineError("Arbeitskachel konnte nicht gelesen werden: " + error.message());
        }
        if (!entry.is_regular_file()) {
            continue;
        }
        if (const auto contribution = parseContribution(entry.path())) {
            contributions.push_back(*contribution);
        }
    }
    std::sort(contributions.begin(), contributions.end(), [](const Contribution& left, const Contribution& right) {
        return left.path.filename().string() < right.path.filename().string();
    });
    return contributions;
}

void writeQualityReport(
    const fs::path& path,
    const RenderResult& result,
    const TileStatistics& tileStatistics,
    const int selectedAttempt) {
    QJsonArray warnings;
    for (const std::string& warning : result.warnings) {
        warnings.append(QString::fromStdString(warning));
    }
    QJsonArray rejectedDetails;
    for (const RejectedDetailImage& rejected : result.rejectedDetailImages) {
        rejectedDetails.append(QJsonObject{
            {QStringLiteral("path"), QString::fromStdWString(rejected.path.wstring())},
            {QStringLiteral("reason"), QString::fromStdString(rejected.reason)},
        });
    }
    const QJsonObject root{
        {QStringLiteral("createdAt"), QDateTime::currentDateTimeUtc().toString(Qt::ISODate)},
        {QStringLiteral("inputImages"), result.inputImages},
        {QStringLiteral("detailInputs"), result.detailInputs},
        {QStringLiteral("connectedImages"), result.connectedImages},
        {QStringLiteral("panoramaWidth"), result.panoramaWidth},
        {QStringLiteral("panoramaHeight"), result.panoramaHeight},
        {QStringLiteral("qualityScore"), result.qualityScore},
        {QStringLiteral("selectedAlignmentAttempt"), selectedAttempt},
        {QStringLiteral("memoryBudgetGiB"), result.memoryBudgetGiB},
        {QStringLiteral("peakTrackedMemoryBytes"), static_cast<qint64>(result.peakTrackedMemoryBytes)},
        {QStringLiteral("largestResidentBatch"), result.largestResidentBatch},
        {QStringLiteral("detailPixels"), static_cast<qint64>(tileStatistics.detailPixels)},
        {QStringLiteral("basePixels"), static_cast<qint64>(tileStatistics.basePixels)},
        {QStringLiteral("uncoveredPixels"), static_cast<qint64>(tileStatistics.uncoveredPixels)},
        {QStringLiteral("rejectedDetailImages"), rejectedDetails},
        {QStringLiteral("warnings"), warnings},
    };
    QFile reportFile(QString::fromStdWString(path.wstring()));
    if (!reportFile.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        throw EngineError("Qualitätsbericht kann nicht geschrieben werden: " + pathString(path));
    }
    reportFile.write(QJsonDocument(root).toJson(QJsonDocument::Indented));
}

void moveCompletedOutput(const fs::path& partial, const fs::path& completed) {
    std::error_code error;
    fs::rename(partial, completed, error);
    if (error) {
        throw EngineError("Fertiger Export konnte nicht umbenannt werden: " + error.message());
    }
}

} // namespace

RenderResult PanoramaEngine::run(const PanoramaProject& project, const ProgressCallback& progress, std::atomic_bool& cancelRequested) {
    if (project.baseDirectory.empty() || project.detailDirectory.empty() || project.workDirectory.empty() || project.outputDirectory.empty()) {
        throw EngineError("Weitwinkel-, Tele-, Arbeits- und Ausgabeordner müssen gewählt werden.");
    }
    if (!project.settings.analysisOnly && !project.settings.exportDng &&
        !project.settings.exportBigTiff && !project.settings.exportJpeg)
        throw EngineError("Kein Ausgabeformat gewählt.");
    if (project.settings.tileSize < 128 || project.settings.tileSize % 16 != 0) {
        throw EngineError("Die Kachelgröße muss mindestens 128 und durch 16 teilbar sein.");
    }
    if (project.settings.memoryBudgetGiB < 4 || project.settings.memoryBudgetGiB > 20) {
        throw EngineError("Das RAM-Budget muss zwischen 4 und 20 GB liegen.");
    }

    const unsigned int hardwareThreads = std::thread::hardware_concurrency();
    const int available=std::max(1,int(hardwareThreads));
    const int threads=project.settings.threads==0 ? std::max(1,available-2) :
        std::clamp(project.settings.threads,1,available);
    cv::setNumThreads(threads);
#ifdef _OPENMP
    omp_set_num_threads(std::min(threads,4));
#endif
    report(progress,"CPU",std::to_string(threads)+" OpenCV-Threads");
    MemoryBudgetTracker memoryTracker(project.settings.memoryBudgetGiB);

    std::error_code directoryError;
    fs::create_directories(project.workDirectory, directoryError);
    if (directoryError) {
        throw EngineError("Arbeitsordner kann nicht erstellt werden: " + directoryError.message());
    }
    fs::create_directories(project.outputDirectory, directoryError);
    if (directoryError) {
        throw EngineError("Ausgabeordner kann nicht erstellt werden: " + directoryError.message());
    }
    const fs::path cacheDirectory = project.workDirectory / "cache" / "previews";
    const fs::path reportsDirectory = project.workDirectory / "reports";
    const fs::path previewDirectory = project.workDirectory / "preview";
    fs::create_directories(cacheDirectory, directoryError);
    fs::create_directories(reportsDirectory, directoryError);
    fs::create_directories(previewDirectory, directoryError);
    if (directoryError) {
        throw EngineError("Projekt-Unterordner können nicht erstellt werden: " + directoryError.message());
    }

    const fs::path projectFile = project.workDirectory / "panorama-project.json";
    ProjectStore::save(project, projectFile);

    report(progress, "Scannen", "Bildordner werden gelesen");
    const std::vector<fs::path> basePaths = discoverImages(project.baseDirectory);
    const std::vector<fs::path> detailPaths = discoverImages(project.detailDirectory);
    if (project.settings.exportDng) {
        for (const auto* paths : {&basePaths,&detailPaths})
            for (const auto& path:*paths) if(!RawDecoder::isRaw(path))
                throw EngineError("Lineares DNG benötigt ausschließlich RAW-Quellen. Für gemischte Ordner bitte TIFF wählen.");
    }
    std::vector<SourceImage> sources;
    std::vector<cv::Mat> previews;
    sources.reserve(basePaths.size() + detailPaths.size());
    previews.reserve(basePaths.size() + detailPaths.size());

    std::vector<std::pair<fs::path, bool>> allPaths;
    allPaths.reserve(basePaths.size() + detailPaths.size());
    for (const fs::path& path : basePaths) {
        allPaths.emplace_back(path, false);
    }
    for (const fs::path& path : detailPaths) {
        allPaths.emplace_back(path, true);
    }

    for (std::size_t index = 0; index < allPaths.size(); ++index) {
        throwIfCancelled(cancelRequested);
        const auto& [path, isDetail] = allPaths.at(index);
        report(progress, "Analysieren", "Vorschau und Metadaten: " + path.filename().string(), static_cast<int>(index), static_cast<int>(allPaths.size()));
        SourceImage source = RawDecoder::inspect(path, isDetail, static_cast<int>(index));
        const fs::path previewPath = cacheDirectory / (previewKey(path, project.settings.previewMaxEdge) + ".png");
        cv::Mat preview;
        if (fs::exists(previewPath)) {
            preview = cv::imread(pathString(previewPath), cv::IMREAD_COLOR);
        }
        if (preview.empty()) {
            preview = RawDecoder::loadPreview(path, project.settings.previewMaxEdge);
            if (!cv::imwrite(pathString(previewPath), preview, {cv::IMWRITE_PNG_COMPRESSION, 1})) {
                throw EngineError("Vorschau kann nicht im Arbeitsordner gespeichert werden: " + pathString(previewPath));
            }
        }
        source.previewWidth = preview.cols;
        source.previewHeight = preview.rows;
        sources.push_back(std::move(source));
        previews.push_back(std::move(preview));
    }

    report(progress, "Analysieren", "Vorschaubilder bereit", static_cast<int>(sources.size()), static_cast<int>(sources.size()));
    std::vector<std::string> warnings;
    std::set<int> excludedSourceIndices;
    std::vector<RejectedDetailImage> rejectedDetailImages;
    StitchCandidate candidate = selectBestLayout(
        sources, previews, project, progress, cancelRequested, reportsDirectory, warnings, excludedSourceIndices, true);
    const fs::path layoutPreview = previewDirectory / "layout-preview.jpg";
    RenderLayout preliminaryPreviewLayout = buildPreviewLayout(candidate, sources, previews, project.settings.projection);
    report(progress, "Qualitaetspruefung", "Telebilder werden gegen ihre Nachbarn geprueft");
    if (!candidate.lens) {
        rejectedDetailImages = verifyDetailConnections(preliminaryPreviewLayout, previews, cancelRequested);
    } else {
        for (const auto& source : sources) {
            if (source.isDetail && std::find(candidate.component.begin(), candidate.component.end(),
                    source.originalIndex) == candidate.component.end()) {
                rejectedDetailImages.push_back({source.path, "Keine stabile Verbindung im gemeinsamen Kameramodell."});
            }
        }
    }
    if (!candidate.lens && !rejectedDetailImages.empty()) {
        for (const RejectedDetailImage& rejected : rejectedDetailImages) {
            const auto source = std::find_if(sources.begin(), sources.end(), [&rejected](const SourceImage& image) {
                return image.path == rejected.path;
            });
            if (source != sources.end()) {
                excludedSourceIndices.insert(source->originalIndex);
            }
            warnings.push_back("Telebild verworfen: " + pathString(rejected.path) + " (" + rejected.reason + ")");
        }
        if (candidate.component.size() - excludedSourceIndices.size() < 2) {
            throw EngineError("Nach der Sicherheitspruefung bleiben zu wenige sichere Telebilder fuer ein Panorama.");
        }
        std::vector<int> safeComponent;
        std::vector<cv::detail::CameraParams> safeCameras;
        safeComponent.reserve(candidate.component.size());
        safeCameras.reserve(candidate.cameras.size());
        for (std::size_t index = 0; index < candidate.component.size(); ++index) {
            if (!excludedSourceIndices.contains(candidate.component.at(index))) {
                safeComponent.push_back(candidate.component.at(index));
                safeCameras.push_back(candidate.cameras.at(index));
            }
        }
        candidate.component = std::move(safeComponent);
        candidate.cameras = std::move(safeCameras);
        warnings.push_back("Unsichere Telebilder wurden aus der stabilen Rastergeometrie entfernt; das finale Layout wird ohne sie berechnet.");
    }
    const auto exposureMessage=planExposure(sources,candidate.component);
    if(!exposureMessage.empty()) {
        warnings.push_back(exposureMessage);
        report(progress,"Belichtung",exposureMessage);
    }
    const RenderLayout fullLayout = buildRenderLayout(candidate, sources, previews, project.settings.projection);
    RenderLayout previewLayout = buildPreviewLayout(candidate, sources, previews, project.settings.projection);
    report(progress, "Nachregistrieren", "Detail-Vorschau für Restbilder wird erzeugt");
    const PreviewMosaic detailMosaic = composeDetailMosaicPreview(previewLayout, previews);
    const cv::Rect previewCrop = largestCoveredRectangle(detailMosaic.coverage);
    RenderLayout layout = cropLayoutToPreviewRect(fullLayout, previewLayout, previewCrop);
    if(project.settings.exportDng) LinearDng::validateSize(layout.width,layout.height,project.settings.tileSize);
    if (previewCrop.size() != detailMosaic.image.size()) {
        warnings.push_back(
            "Automatischer Beschnitt entfernt schwarze Projektionsränder: "
            + std::to_string(fullLayout.width) + " x " + std::to_string(fullLayout.height)
            + " auf " + std::to_string(layout.width) + " x " + std::to_string(layout.height) + " Pixel.");
    }
    report(progress, "Basis registrieren", "Weitwinkel-Ebene wird am Tele-Raster ausgerichtet");
    const BaseRegistration baseRegistration = registerBaseLayer(sources, previews, previewLayout);
    const cv::Mat baseHomography = scaleAndTranslateBaseHomography(
        baseRegistration,
        previews.at(baseRegistration.source.originalIndex),
        previewLayout,
        fullLayout);
    warnings.push_back(
        "Weitwinkel-Basis separat registriert: " + std::to_string(baseRegistration.inliers)
        + " Kontrollpunkte, Inlier-Anteil " + std::to_string(static_cast<int>(std::lround(baseRegistration.inlierRatio * 100.0))) + "%.");
    const std::vector<BaseRegistration> recoveredDetails = candidate.lens ? std::vector<BaseRegistration>{} : registerUnmatchedDetails(
        sources,
        previews,
        candidate.component,
        excludedSourceIndices,
        detailMosaic.image);
    if (!recoveredDetails.empty()) {
        warnings.push_back(std::to_string(recoveredDetails.size()) + " Telebild(er) wurden gegen die sichere Detail-Vorschau nachregistriert.");
    }
    if (candidate.lens) {
        const auto& fit = *candidate.lens;
        warnings.push_back("Kontrollpunkte: " + std::to_string(fit.controls)
            + ", Median vor/nach lokaler Korrektur (Vorschau px): " + std::to_string(fit.before)
            + " / " + std::to_string(fit.medianError) + ", P90: " + std::to_string(fit.p90Error));
    }
    const int connectedDetailCount = static_cast<int>(candidate.component.size() + recoveredDetails.size());
    if (connectedDetailCount < static_cast<int>(detailPaths.size())) {
        warnings.push_back(std::to_string(detailPaths.size() - connectedDetailCount) + " Telebild(er) konnten nicht sicher verbunden werden. Die Basis wird nur für tatsächlich fehlende Pixel verwendet.");
    }
    report(progress, "Nahtsuche", "Belichtung und Übergänge der Tele-Ebene werden optimiert");
    if(layout.images.front().source.balance.enabled) {
        // Keep the original contrast for SIFT. Only switch to linear samples
        // after all geometry and the base layer have been registered.
        const int n=int(layout.images.size());
        for(int start=0;start<n;start+=3) {
            throwIfCancelled(cancelRequested);
            report(progress,"Belichtung","Lineare RAW-Messung mit gemeinsamem Weißabgleich",start,n);
            cv::parallel_for_(cv::Range(start,std::min(start+3,n)),[&](cv::Range group) {
#ifdef _OPENMP
                int old=omp_get_max_threads();
                omp_set_num_threads(1);
#endif
                for(int i=group.start;i<group.end;++i) {
                    const auto& src=layout.images[i].source;
                    previews.at(src.originalIndex)=RawDecoder::meteringPreview(src);
                }
#ifdef _OPENMP
                omp_set_num_threads(old);
#endif
            });
        }
    }
    const BlendPreparation blendPreparation = prepareDetailBlending(
        previewLayout,
        previews,
        sources.size(),
        project.workDirectory / "seams",
        project.settings.featherPixels,
        layout,
        warnings,
        progress,
        cancelRequested);
    cv::imwrite(pathString(layoutPreview), blendPreparation.preview(previewCrop), {cv::IMWRITE_JPEG_QUALITY, 92});
    warnings.push_back("Belichtungsausgleich und Nahtmasken berechnet. Der Export mischt fünf Frequenzbänder.");
    report(progress, "Layout", "Finales Layout: " + std::to_string(layout.width) + " x " + std::to_string(layout.height) + " Pixel");

    if (project.settings.analysisOnly) {
        RenderResult result;
        result.projectFile = projectFile;
        result.previewFile = layoutPreview;
        result.qualityReportFile = reportsDirectory / "quality-report.json";
        result.panoramaWidth = layout.width;
        result.panoramaHeight = layout.height;
        result.connectedImages = connectedDetailCount;
        result.inputImages = static_cast<int>(sources.size());
        result.detailInputs = static_cast<int>(detailPaths.size());
        result.memoryBudgetGiB = project.settings.memoryBudgetGiB;
        result.peakTrackedMemoryBytes = memoryTracker.peakBytes();
        result.largestResidentBatch = memoryTracker.largestBatch();
        result.qualityScore = static_cast<double>(connectedDetailCount) / detailPaths.size() * 10000.0;
        result.rejectedDetailImages = rejectedDetailImages;
        result.warnings = std::move(warnings);
        writeQualityReport(result.qualityReportFile, result, {}, candidate.attempt);
        report(progress, "Fertig", "Analyse abgeschlossen; es wurde kein RAW-Render gestartet", 1, 1);
        return result;
    }

    const fs::path contributionRoot = project.workDirectory / "contributions";
    fs::remove_all(contributionRoot, directoryError);
    if (directoryError) {
        throw EngineError("Alte Arbeitskacheln konnten nicht bereinigt werden: " + directoryError.message());
    }
    fs::create_directories(contributionRoot, directoryError);
    if (directoryError) {
        throw EngineError("Arbeitskacheln können nicht erstellt werden: " + directoryError.message());
    }

    const int projectedImageCount = static_cast<int>(layout.images.size() + recoveredDetails.size()) + 1;
    report(progress, "Projizieren", "Weitwinkel-Basis wird als Lückenfüller projiziert", 0, projectedImageCount);
    writeHomographyContribution(baseRegistration, baseHomography, layout, project, contributionRoot, memoryTracker, cancelRequested, false);
    for (std::size_t index = 0; index < recoveredDetails.size(); ++index) {
        throwIfCancelled(cancelRequested);
        const BaseRegistration& registration = recoveredDetails.at(index);
        report(progress, "Nachregistrieren", "Tele-RAW wird gegen Detail-Vorschau ergänzt: " + registration.source.path.filename().string(), static_cast<int>(index) + 1, static_cast<int>(recoveredDetails.size()));
        const cv::Mat homography = scaleAndTranslateBaseHomography(
            registration,
            previews.at(registration.source.originalIndex),
            previewLayout,
            fullLayout);
        writeHomographyContribution(registration, homography, layout, project, contributionRoot, memoryTracker, cancelRequested, true);
    }
    for (std::size_t batchStart = 0; batchStart < layout.images.size();) {
        std::size_t batchEnd = batchStart;
        std::uint64_t reservedBytes = 0;
        while (batchEnd < layout.images.size()) {
            const std::uint64_t imageBytes = estimatedResidentBytes(layout.images.at(batchEnd).source);
            if (batchEnd > batchStart && reservedBytes + imageBytes > memoryTracker.batchTargetBytes()) {
                break;
            }
            reservedBytes += imageBytes;
            ++batchEnd;
            if (reservedBytes >= memoryTracker.batchTargetBytes()) {
                break;
            }
        }
        memoryTracker.beginBatch(reservedBytes, static_cast<int>(batchEnd - batchStart));
        std::vector<DecodedDetailFrame> frames = decodeDetailBatch(layout.images, batchStart, batchEnd, project.settings.exportDng, cancelRequested);
        for (DecodedDetailFrame& frame : frames) {
            throwIfCancelled(cancelRequested);
            const LayoutImage& image = layout.images.at(frame.layoutIndex);
            report(progress, "Projizieren", "Tele-RAW wird aus der RAM-Bildgruppe projiziert: " + image.source.path.filename().string(), static_cast<int>(frame.layoutIndex + recoveredDetails.size()) + 1, projectedImageCount);
            writeContributionsForImage(
                image,
                blendPreparation.parameters.at(image.source.originalIndex),
                frame.image,
                layout,
                project,
                contributionRoot,
                memoryTracker,
                cancelRequested);
            frame.image.release();
        }
        memoryTracker.endBatch();
        batchStart = batchEnd;
    }

    const std::optional<fs::path> completedTiff = project.settings.exportBigTiff
        ? std::optional<fs::path>(project.outputDirectory / (project.exportName + ".tif"))
        : std::nullopt;
    std::optional<fs::path> completedJpeg;
    if (project.settings.exportJpeg && TileExporter::canWriteJpeg(layout.width, layout.height, project.settings.tileSize)) {
        completedJpeg = project.outputDirectory / (project.exportName + ".jpg");
    } else if (project.settings.exportJpeg) {
        warnings.push_back("Das Panorama überschreitet die JPEG-Grenze. Es bleibt beim BigTIFF; die Layout-Vorschau ist das JPEG zur Ansicht.");
    }
    const std::optional<fs::path> completedDng = project.settings.exportDng
        ? std::optional<fs::path>(project.outputDirectory / (project.exportName + ".dng"))
        : std::nullopt;
    const auto partialDng = project.outputDirectory / (project.exportName + ".dng.partial");
    if (!completedTiff && !completedJpeg && !completedDng) {
        throw EngineError("Weder BigTIFF noch JPEG sind als Ausgabe möglich.");
    }

    const std::optional<fs::path> partialTiff = completedTiff
        ? std::optional<fs::path>(completedTiff->string() + ".partial")
        : std::nullopt;
    const std::optional<fs::path> partialJpeg = completedJpeg
        ? std::optional<fs::path>(completedJpeg->string() + ".partial")
        : std::nullopt;
    if (partialTiff) {
        fs::remove(*partialTiff, directoryError);
    }
    if (partialJpeg) {
        fs::remove(*partialJpeg, directoryError);
    }

    TileStatistics tileStatistics;
    const int tilesX = (layout.width + project.settings.tileSize - 1) / project.settings.tileSize;
    const int tilesY = (layout.height + project.settings.tileSize - 1) / project.settings.tileSize;
    report(progress, "Rendern", "Kachel-Master wird geschrieben", 0, tilesX * tilesY);
    {
        TileExporter exporter(partialTiff, partialJpeg, layout.width, layout.height, project.settings.tileSize, project.settings.jpegQuality);
        std::unique_ptr<LinearDng> dng;
        if(completedDng) dng=std::make_unique<LinearDng>(partialDng,layout.width,layout.height,
            project.settings.tileSize,blendPreparation.preview(previewCrop));
        int completedTiles = 0;
        for (int tileY = 0; tileY < tilesY; ++tileY) {
            throwIfCancelled(cancelRequested);
            exporter.beginRow(tileY);
            struct OutputTile {
                cv::Mat color, view, linear;
                TileStatistics stats;
                fs::path directory;
            };
            const int tileSize=project.settings.tileSize;
            const auto bytes=uint64_t(tileSize+2*kHalo)*(tileSize+2*kHalo)*192;
            const int batch=std::min({threads,8,int(std::max<uint64_t>(1,
                (uint64_t(project.settings.memoryBudgetGiB)<<28)/bytes))});
            for(int start=0;start<tilesX;start+=batch) {
                throwIfCancelled(cancelRequested);
                int count=std::min(batch,tilesX-start);
                std::vector<OutputTile> tiles(count);
                cv::parallel_for_(cv::Range(0,count),[&](cv::Range range) {
                    for(int i=range.start;i<range.end;++i) {
                        auto& t=tiles[i];
                        int x=start+i;
                        t.directory=contributionRoot/("tile_"+std::to_string(x)+"_"+std::to_string(tileY));
                        t.color=compositeTile(contributionsForTile(t.directory),
                            std::min(tileSize,layout.width-x*tileSize),std::min(tileSize,layout.height-tileY*tileSize),
                            t.stats,completedJpeg && project.settings.viewJpeg ? &t.view : nullptr,
                            dng ? &t.linear : nullptr,layout.images.front().source.balance.lift);
                    }
                });
                // Keep file encoders and progress reporting on the owning thread.
                for (int i=0;i<count;++i) {
                    auto& t=tiles[i];
                    tileStatistics.detailPixels+=t.stats.detailPixels;
                    tileStatistics.basePixels+=t.stats.basePixels;
                    tileStatistics.uncoveredPixels+=t.stats.uncoveredPixels;
                    if(dng) dng->write(start+i,tileY,t.linear);
                    exporter.writeTile(start+i,tileY,t.color,t.view);
                    fs::remove_all(t.directory,directoryError);
                    if(directoryError) throw EngineError("Arbeitskachel konnte nicht entfernt werden.");
                }
                completedTiles+=count;
                report(progress,"Rendern","Kacheln zusammenfügen",completedTiles,tilesX*tilesY);
            }
            exporter.endRow();
        }
        exporter.finish();
        if(dng) dng->finish();
    }
    fs::remove_all(contributionRoot, directoryError);

    if (tileStatistics.uncoveredPixels > 0) {
        warnings.push_back("Achtung, Pixel ohne Bildabdeckung: " + std::to_string(tileStatistics.uncoveredPixels));
    }
    if(completedDng) moveCompletedOutput(partialDng,*completedDng);
    if (partialTiff && completedTiff) {
        moveCompletedOutput(*partialTiff, *completedTiff);
    }
    if (partialJpeg && completedJpeg) {
        moveCompletedOutput(*partialJpeg, *completedJpeg);
    }

    RenderResult result;
    result.projectFile = projectFile;
    result.previewFile = layoutPreview;
    result.qualityReportFile = reportsDirectory / "quality-report.json";
    result.dngFile = completedDng;
    result.bigTiffFile = completedTiff;
    result.jpegFile = completedJpeg;
    result.panoramaWidth = layout.width;
    result.panoramaHeight = layout.height;
    result.connectedImages = connectedDetailCount;
    result.inputImages = static_cast<int>(sources.size());
    result.detailInputs = static_cast<int>(detailPaths.size());
    result.memoryBudgetGiB = project.settings.memoryBudgetGiB;
    result.peakTrackedMemoryBytes = memoryTracker.peakBytes();
    result.largestResidentBatch = memoryTracker.largestBatch();
    result.qualityScore = static_cast<double>(connectedDetailCount) / detailPaths.size() * 10000.0;
    result.rejectedDetailImages = rejectedDetailImages;
    result.warnings = std::move(warnings);
    writeQualityReport(result.qualityReportFile, result, tileStatistics, candidate.attempt);
    report(progress, "Fertig", "Panorama und Qualitätsbericht wurden erstellt", 1, 1);
    return result;
}

} // namespace panorama
