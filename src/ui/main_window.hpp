#pragma once

#include "core/project_types.hpp"

#include <QMainWindow>
#include <QElapsedTimer>

#include <atomic>

class QCheckBox;
class QComboBox;
class QLabel;
class QLineEdit;
class QPlainTextEdit;
class QProgressBar;
class QPushButton;
class QSpinBox;
class QTimer;
class QThread;

namespace panorama {

class ZoomablePreview;

class PanoramaWorker final : public QObject {
    Q_OBJECT

public:
    explicit PanoramaWorker(PanoramaProject project);

public slots:
    void run();
    void requestCancel();

signals:
    void progress(const QString& phase, const QString& message, int completed, int total);
    void completed(const QString& summary, const QString& previewPath);
    void failed(const QString& error);

private:
    PanoramaProject project_;
    std::atomic_bool cancelRequested_ = false;
};

class MainWindow final : public QMainWindow {
    Q_OBJECT

public:
    MainWindow();
    ~MainWindow() override;

private slots:
    void chooseBaseDirectory();
    void chooseDetailDirectory();
    void chooseWorkDirectory();
    void chooseOutputDirectory();
    void startRendering();
    void cancelRendering();
    void updateProgress(const QString& phase, const QString& message, int completed, int total);
    void renderingFinished(const QString& summary, const QString& previewPath);
    void renderingFailed(const QString& error);

private:
    PanoramaProject projectFromForm() const;
    void setRunning(bool running);
    void appendLog(const QString& message);
    void showPreview(const QString& path, bool overview = false);
    QString previewPath_;
    bool reduced_ = false;
    void rememberForm();
    void restoreForm();

    QLineEdit* baseDirectory_ = nullptr;
    QLineEdit* detailDirectory_ = nullptr;
    QLineEdit* workDirectory_ = nullptr;
    QLineEdit* outputDirectory_ = nullptr;
    QLineEdit* exportName_ = nullptr;
    QComboBox* projection_ = nullptr;
    QSpinBox* jpegQuality_ = nullptr;
    QSpinBox* memoryBudget_ = nullptr;
    QSpinBox* featureRange_ = nullptr;
    QSpinBox* gridColumns_ = nullptr;
    QSpinBox* qualityAttempts_ = nullptr;
    QCheckBox* exportBigTiff_ = nullptr;
    QCheckBox* viewJpeg_ = nullptr;
    QCheckBox* exportJpeg_ = nullptr;
    QPushButton* startButton_ = nullptr;
    QPushButton* cancelButton_ = nullptr;
    QProgressBar* progressBar_ = nullptr;
    QPlainTextEdit* log_ = nullptr;
    ZoomablePreview* preview_ = nullptr;
    QCheckBox* exportDng_ = nullptr;
    QSpinBox* threads_ = nullptr;
    QWidget* settingsPane_ = nullptr;
    QLabel* imageName_ = nullptr;
    QLabel* phase_ = nullptr;
    QLabel* elapsed_ = nullptr;
    QTimer* timer_ = nullptr;
    QElapsedTimer clock_;
    QLabel* qualitySummary_ = nullptr;
    QThread* workerThread_ = nullptr;
    PanoramaWorker* worker_ = nullptr;
};

} // namespace panorama
