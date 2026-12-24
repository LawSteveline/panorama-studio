#include "core/project_store.hpp"

#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QString>

namespace panorama {
namespace {

QString projectionName(const Projection projection) {
    switch (projection) {
    case Projection::Spherical:
        return QStringLiteral("spherical");
    case Projection::Cylindrical:
        return QStringLiteral("cylindrical");
    case Projection::Planar:
        return QStringLiteral("planar");
    }
    return QStringLiteral("spherical");
}

Projection projectionFromName(const QString& name) {
    if (name == QStringLiteral("cylindrical")) {
        return Projection::Cylindrical;
    }
    if (name == QStringLiteral("planar")) {
        return Projection::Planar;
    }
    return Projection::Spherical;
}

QString pathToJson(const fs::path& path) {
    return QString::fromStdWString(path.wstring());
}

fs::path pathFromJson(const QJsonValue& value) {
    return fs::path(value.toString().toStdWString());
}

} // namespace

void ProjectStore::save(const PanoramaProject& project, const fs::path& path) {
    const RenderSettings& settings = project.settings;
    const QJsonObject settingsObject{
        {QStringLiteral("projection"), projectionName(settings.projection)},
        {QStringLiteral("previewMaxEdge"), settings.previewMaxEdge},
        {QStringLiteral("jpegQuality"), settings.jpegQuality},
        {QStringLiteral("tileSize"), settings.tileSize},
        {QStringLiteral("memoryBudgetGiB"), settings.memoryBudgetGiB},
        {QStringLiteral("featureRange"), settings.featureRange},
        {QStringLiteral("gridColumns"), settings.gridColumns},
        {QStringLiteral("maxQualityAttempts"), settings.maxQualityAttempts},
        {QStringLiteral("featherPixels"), settings.featherPixels},
        {QStringLiteral("exportDng"), settings.exportDng},
        {QStringLiteral("threads"), settings.threads},
        {QStringLiteral("exportBigTiff"), settings.exportBigTiff},
        {QStringLiteral("viewJpeg"), settings.viewJpeg},
        {QStringLiteral("exportJpeg"), settings.exportJpeg},
        {QStringLiteral("analysisOnly"), settings.analysisOnly},
    };
    const QJsonObject root{
        {QStringLiteral("schemaVersion"), 1},
        {QStringLiteral("baseDirectory"), pathToJson(project.baseDirectory)},
        {QStringLiteral("detailDirectory"), pathToJson(project.detailDirectory)},
        {QStringLiteral("workDirectory"), pathToJson(project.workDirectory)},
        {QStringLiteral("outputDirectory"), pathToJson(project.outputDirectory)},
        {QStringLiteral("exportName"), QString::fromStdString(project.exportName)},
        {QStringLiteral("settings"), settingsObject},
    };

    std::error_code error;
    fs::create_directories(path.parent_path(), error);
    if (error) {
        throw EngineError("Projektordner konnte nicht erstellt werden: " + error.message());
    }

    QFile file(QString::fromStdWString(path.wstring()));
    if (!file.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
        throw EngineError("Projektdatei kann nicht geschrieben werden: " + path.string());
    }
    file.write(QJsonDocument(root).toJson(QJsonDocument::Indented));
}

PanoramaProject ProjectStore::load(const fs::path& path) {
    QFile file(QString::fromStdWString(path.wstring()));
    if (!file.open(QIODevice::ReadOnly)) {
        throw EngineError("Projektdatei kann nicht gelesen werden: " + path.string());
    }
    const QJsonDocument document = QJsonDocument::fromJson(file.readAll());
    if (!document.isObject()) {
        throw EngineError("Projektdatei ist ungültig: " + path.string());
    }

    const QJsonObject root = document.object();
    const QJsonObject settingsObject = root.value(QStringLiteral("settings")).toObject();
    PanoramaProject project;
    project.baseDirectory = pathFromJson(root.value(QStringLiteral("baseDirectory")));
    project.detailDirectory = pathFromJson(root.value(QStringLiteral("detailDirectory")));
    project.workDirectory = pathFromJson(root.value(QStringLiteral("workDirectory")));
    project.outputDirectory = pathFromJson(root.value(QStringLiteral("outputDirectory")));
    project.exportName = root.value(QStringLiteral("exportName")).toString(QStringLiteral("panorama")).toStdString();
    project.settings.projection = projectionFromName(settingsObject.value(QStringLiteral("projection")).toString());
    project.settings.previewMaxEdge = settingsObject.value(QStringLiteral("previewMaxEdge")).toInt(1400);
    project.settings.jpegQuality = settingsObject.value(QStringLiteral("jpegQuality")).toInt(96);
    project.settings.tileSize = settingsObject.value(QStringLiteral("tileSize")).toInt(512);
    project.settings.memoryBudgetGiB = settingsObject.value(QStringLiteral("memoryBudgetGiB")).toInt(12);
    project.settings.featureRange = settingsObject.value(QStringLiteral("featureRange")).toInt(12);
    project.settings.gridColumns = settingsObject.value(QStringLiteral("gridColumns")).toInt(0);
    project.settings.maxQualityAttempts = settingsObject.value(QStringLiteral("maxQualityAttempts")).toInt(3);
    project.settings.featherPixels = settingsObject.value(QStringLiteral("featherPixels")).toInt(96);
    project.settings.exportDng = settingsObject.value(QStringLiteral("exportDng")).toBool();
    project.settings.threads = settingsObject.value(QStringLiteral("threads")).toInt();
    project.settings.exportBigTiff = settingsObject.value(QStringLiteral("exportBigTiff")).toBool(true);
    project.settings.viewJpeg = settingsObject.value(QStringLiteral("viewJpeg")).toBool(false);
    project.settings.exportJpeg = settingsObject.value(QStringLiteral("exportJpeg")).toBool(true);
    project.settings.analysisOnly = settingsObject.value(QStringLiteral("analysisOnly")).toBool(false);
    return project;
}

} // namespace panorama
