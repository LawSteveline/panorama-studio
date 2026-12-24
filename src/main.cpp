#include "ui/main_window.hpp"

#include "core/panorama_engine.hpp"

#include <QApplication>
#include <QCommandLineOption>
#include <QCommandLineParser>
#include <QCoreApplication>
#include <QTextStream>
#include <QTimer>

#include <atomic>
#include <filesystem>

namespace {

int runHeadless(QCommandLineParser& parser) {
    const QString base = parser.value(QStringLiteral("base"));
    const QString detail = parser.value(QStringLiteral("detail"));
    const QString work = parser.value(QStringLiteral("work"));
    const QString output = parser.value(QStringLiteral("output"));
    if (base.isEmpty() || detail.isEmpty() || work.isEmpty() || output.isEmpty()) {
        QTextStream(stderr) << "--headless benötigt --base, --detail, --work und --output.\n";
        return 2;
    }

    panorama::PanoramaProject project;
    project.baseDirectory = std::filesystem::path(base.toStdWString());
    project.detailDirectory = std::filesystem::path(detail.toStdWString());
    project.workDirectory = std::filesystem::path(work.toStdWString());
    project.outputDirectory = std::filesystem::path(output.toStdWString());
    project.exportName = parser.value(QStringLiteral("name")).toStdString();
    if (project.exportName.empty()) {
        project.exportName = "panorama";
    }
    const QString projection = parser.value(QStringLiteral("projection")).toLower();
    if (projection == QStringLiteral("cylindrical")) {
        project.settings.projection = panorama::Projection::Cylindrical;
    } else if (projection == QStringLiteral("planar")) {
        project.settings.projection = panorama::Projection::Planar;
    }
    project.settings.maxQualityAttempts = parser.value(QStringLiteral("attempts")).toInt();
    if (project.settings.maxQualityAttempts <= 0) {
        project.settings.maxQualityAttempts = 3;
    }
    project.settings.exportDng = parser.isSet(QStringLiteral("dng"));
    project.settings.exportBigTiff = !parser.isSet(QStringLiteral("no-tiff"));
    project.settings.threads = parser.value(QStringLiteral("threads")).toInt();
    project.settings.exportJpeg = !parser.isSet(QStringLiteral("no-jpeg"));
    project.settings.viewJpeg = parser.isSet(QStringLiteral("view-jpeg"));
    project.settings.analysisOnly = parser.isSet(QStringLiteral("analyze-only"));
    project.settings.previewMaxEdge = parser.value(QStringLiteral("preview-edge")).toInt();
    if (project.settings.previewMaxEdge < 320) {
        project.settings.previewMaxEdge = 1400;
    }
    project.settings.gridColumns = parser.value(QStringLiteral("grid-columns")).toInt();
    project.settings.memoryBudgetGiB = parser.value(QStringLiteral("memory-gb")).toInt();
    if (project.settings.memoryBudgetGiB < 4 || project.settings.memoryBudgetGiB > 20) {
        project.settings.memoryBudgetGiB = 12;
    }

    std::atomic_bool cancelled = false;
    try {
        panorama::PanoramaEngine engine;
        const panorama::RenderResult result = engine.run(project, [](const panorama::ProgressUpdate& update) {
            QTextStream(stdout) << '[' << QString::fromStdString(update.phase) << "] "
                                << QString::fromStdString(update.message) << " ("
                                << update.completed << '/' << update.total << ")\n";
        }, cancelled);
        QTextStream(stdout) << "Fertig: " << result.panoramaWidth << 'x' << result.panoramaHeight << " Pixel\n";
        return 0;
    } catch (const std::exception& error) {
        QTextStream(stderr) << "Fehler: " << error.what() << '\n';
        return 1;
    }
}

} // namespace

int main(int argc, char* argv[]) {
    QApplication application(argc, argv);
    QCoreApplication::setOrganizationName(QStringLiteral("Panorama Studio"));
    QCoreApplication::setApplicationName(QStringLiteral("Panorama Studio"));

#ifdef PANORAMA_UI_TEST
    if (application.arguments().contains("--ui-test") && application.platformName()=="offscreen") {
        panorama::MainWindow window;
        window.show();
        QTimer::singleShot(1500,&window,[&]{
            application.exit(window.grab().save("interface.png") ? 0 : 1);
        });
        return application.exec();
    }
#endif
    QCommandLineParser parser;
    parser.setApplicationDescription(QStringLiteral("Panorama Studio"));
    parser.addHelpOption();
    parser.addOption(QCommandLineOption(QStringLiteral("headless"), QStringLiteral("Ohne Oberfläche ausführen.")));
    parser.addOption(QCommandLineOption(QStringLiteral("base"), QStringLiteral("Weitwinkel-Ordner."), QStringLiteral("folder")));
    parser.addOption(QCommandLineOption(QStringLiteral("detail"), QStringLiteral("Tele-Ordner."), QStringLiteral("folder")));
    parser.addOption(QCommandLineOption(QStringLiteral("work"), QStringLiteral("Arbeitsordner auf der NVMe."), QStringLiteral("folder")));
    parser.addOption(QCommandLineOption(QStringLiteral("output"), QStringLiteral("Ausgabeordner."), QStringLiteral("folder")));
    parser.addOption(QCommandLineOption(QStringLiteral("name"), QStringLiteral("Exportname ohne Endung."), QStringLiteral("name"), QStringLiteral("panorama")));
    parser.addOption(QCommandLineOption(QStringLiteral("projection"), QStringLiteral("spherical, cylindrical oder planar."), QStringLiteral("projection"), QStringLiteral("spherical")));
    parser.addOption(QCommandLineOption(QStringLiteral("attempts"), QStringLiteral("Anzahl Ausrichtungsversuche."), QStringLiteral("count"), QStringLiteral("3")));
    parser.addOption(QCommandLineOption(QStringLiteral("preview-edge"), QStringLiteral("Lange Kante der Analysevorschauen in Pixeln."), QStringLiteral("pixels"), QStringLiteral("1400")));
    parser.addOption(QCommandLineOption(QStringLiteral("grid-columns"), QStringLiteral("Optionale Spaltenzahl eines Schlangenrasters."), QStringLiteral("count"), QStringLiteral("0")));
    parser.addOption(QCommandLineOption(QStringLiteral("memory-gb"), QStringLiteral("RAM-Budget fuer Bildgruppen in GB (4 bis 20)."), QStringLiteral("gb"), QStringLiteral("12")));
    parser.addOption(QCommandLineOption(QStringLiteral("no-jpeg"), QStringLiteral("Nur BigTIFF exportieren.")));
    parser.addOption(QCommandLineOption(QStringLiteral("analyze-only"), QStringLiteral("Nur Geometrie analysieren, ohne RAW-Render.")));
    parser.addOption(QCommandLineOption(QStringLiteral("view-jpeg"), QStringLiteral("Schatten im JPEG aufhellen und Details nachschärfen.")));
    parser.addOption(QCommandLineOption("dng", "16-Bit Linear-DNG aus RAW-Dateien erstellen."));
    parser.addOption(QCommandLineOption("no-tiff", "Kein TIFF erstellen."));
    parser.addOption(QCommandLineOption("threads", "CPU-Threads für OpenCV, 0 für Automatik.", "count", "0"));
    parser.process(application);
    if (parser.isSet(QStringLiteral("headless"))) {
        return runHeadless(parser);
    }

    panorama::MainWindow window;
    window.show();
    return application.exec();
}
