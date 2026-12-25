#include "ui/main_window.hpp"

#include "core/panorama_engine.hpp"
#include "ui/zoomable_preview.hpp"

#include <QCheckBox>
#include <QComboBox>
#include <QDateTime>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QFrame>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QImageReader>
#include <opencv2/imgcodecs.hpp>
#include <QLineEdit>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QProgressBar>
#include <QPushButton>
#include <QSettings>
#include <QSpinBox>
#include <QSplitter>
#include <QStatusBar>
#include <QTimer>
#include <QScrollArea>
#include <QShortcut>
#include <QDesktopServices>
#include <QUrl>
#include <QStyleFactory>
#include <QApplication>
#include <QThread>
#include <QVBoxLayout>
#include <QWidget>

#include <filesystem>

namespace panorama {
namespace {

QWidget* directoryPicker(const QString& title, QLineEdit*& lineEdit, QPushButton*& button) {
    auto* container = new QWidget;
    auto* layout = new QHBoxLayout(container);
    layout->setContentsMargins(0, 0, 0, 0);
    lineEdit = new QLineEdit;
    lineEdit->setPlaceholderText(title);
    QObject::connect(lineEdit,&QLineEdit::textChanged,lineEdit,&QWidget::setToolTip);
    button = new QPushButton(QStringLiteral("…"));
    button->setFixedWidth(34);
    button->setToolTip(title);
    button->setAccessibleName(title);
    layout->addWidget(lineEdit, 1);
    layout->addWidget(button);
    return container;
}

QString projectionLabel(const Projection projection) {
    switch (projection) {
    case Projection::Spherical:
        return QStringLiteral("Kugelprojektion");
    case Projection::Cylindrical:
        return QStringLiteral("Zylinderprojektion");
    case Projection::Planar:
        return QStringLiteral("Perspektivisch / planar");
    }
    return QStringLiteral("Kugelprojektion");
}

Projection projectionFromIndex(const int index) {
    if (index == 1) {
        return Projection::Cylindrical;
    }
    if (index == 2) {
        return Projection::Planar;
    }
    return Projection::Spherical;
}

int indexFromProjection(const Projection projection) {
    switch (projection) {
    case Projection::Spherical:
        return 0;
    case Projection::Cylindrical:
        return 1;
    case Projection::Planar:
        return 2;
    }
    return 0;
}

QString defaultProjectDirectory(const QString& child) {
    return QDir::cleanPath(QDir::current().filePath(QStringLiteral("data/") + child));
}

} // namespace

PanoramaWorker::PanoramaWorker(PanoramaProject project)
    : project_(std::move(project)) {
}

void PanoramaWorker::run() {
    try {
        PanoramaEngine engine;
        const RenderResult result = engine.run(
            project_,
            [this](const ProgressUpdate& update) {
                emit progress(
                    QString::fromStdString(update.phase),
                    QString::fromStdString(update.message),
                    update.completed,
                    update.total);
            },
            cancelRequested_);

        QStringList outputs;
        if (result.dngFile) outputs << QStringLiteral("DNG: %1").arg(QString::fromStdWString(result.dngFile->wstring()));
        if (result.jpegFile) {
            outputs << QStringLiteral("JPEG: %1").arg(QString::fromStdWString(result.jpegFile->wstring()));
        }
        if (result.bigTiffFile) {
            outputs << QStringLiteral("BigTIFF: %1").arg(QString::fromStdWString(result.bigTiffFile->wstring()));
        }
        outputs << QStringLiteral("Qualitätsbericht: %1").arg(QString::fromStdWString(result.qualityReportFile.wstring()));
        QString quality = QStringLiteral("RAM: %1 GB, größte Bildgruppe: %2, verworfene Telebilder: %3")
            .arg(result.memoryBudgetGiB)
            .arg(result.largestResidentBatch)
            .arg(result.rejectedDetailImages.size());
        for (const auto& note : result.warnings) {
            if (note.starts_with("Automatischer RAW-Abgleich") || note.starts_with("Belichtungsabgleich:") ||
                note.starts_with("Starke Belichtungsunterschiede") || note.starts_with("Uneinheitliche Kameras"))
                quality += "\n" + QString::fromStdString(note);
        }
        const QString summary = QStringLiteral("Fertig: %1 von %2 Telebildern verbunden, %3 × %4 Pixel.\n%5\n%6")
            .arg(result.connectedImages)
            .arg(result.detailInputs)
            .arg(result.panoramaWidth)
            .arg(result.panoramaHeight)
            .arg(quality)
            .arg(outputs.join(QStringLiteral("\n")));
        for (const auto& note : result.warnings)
            emit progress(QStringLiteral("Bericht"), QString::fromStdString(note), 0, 0);
        const fs::path displayFile = result.jpegFile ? *result.jpegFile : result.previewFile;
        emit completed(summary, QString::fromStdWString(displayFile.wstring()));
    } catch (const std::exception& error) {
        emit failed(QString::fromUtf8(error.what()));
    }
}

void PanoramaWorker::requestCancel() {
    cancelRequested_.store(true);
}

MainWindow::MainWindow() {
    setWindowTitle("Panorama Studio");
    resize(1370,865);
    QApplication::setStyle(QStyleFactory::create("Fusion"));
    setStyleSheet(R"(
        QWidget {background:#171c22; color:#e4ebef; font: 13px "Segoe UI";}
        QWidget:disabled {color:#73808b;}
        QLabel#brand {font: 600 23px "Segoe UI"; letter-spacing:-.6px;}
        QLabel#sub {color:#97a9b5;}
        QLabel#badge {background:#203938;color:#83dfca;border-radius:5px;padding:5px 10px;font-weight:600;}
        QLabel#phase {font-weight:600;color:#80dec5;}
        QGroupBox {background:#1e252e; border:1px solid #303a45; border-radius:10px;
            padding:31px 12px 12px 12px; margin-top:1px;}
        QGroupBox::title {subcontrol-origin:margin; subcontrol-position:top left; left:14px; top:10px;
            color:#89dfc9; font-weight:600; background:transparent;}
        QGroupBox QWidget {background:transparent;}
        QLineEdit, QSpinBox, QComboBox, QGroupBox QLineEdit, QGroupBox QComboBox, QGroupBox QSpinBox,
        QPlainTextEdit {background:#12171d; color:#f1f5f7; border:1px solid #374350;
            border-radius:5px; padding:5px 7px; min-height:19px; selection-background-color:#33655f;}
        QLineEdit:focus,QComboBox:focus,QSpinBox:focus {border-color:#77d6bf;}
        QComboBox QAbstractItemView {background:#242d36; selection-background-color:#30655d;}
        QPushButton, QGroupBox QPushButton {background:#28323d; color:#e1e9ee; border:1px solid #374350;
            border-radius:6px; padding:7px 11px; font-weight:500;}
        QPushButton:hover, QPushButton:checked {background:#354653; border-color:#54717c;}
        QPushButton#primary {background:#80dfc5;color:#092922;font-weight:600;border:0;padding:12px;}
        QPushButton#primary:hover {background:#a1efdb;}
        QPushButton#primary:disabled, QPushButton:disabled {background:#232a33;color:#73808b;}
        QCheckBox {spacing:8px; padding:2px 0;}
        QCheckBox::indicator {width:16px;height:16px;}
        QCheckBox::indicator:unchecked {background:#12171d;border:1px solid #536474;border-radius:4px;}
        QCheckBox::indicator:unchecked:hover {border-color:#85dfc7;}
        QCheckBox::indicator:checked {image:url(:/controls/tick.xpm);background:#28786c;border:1px solid #73d5be;border-radius:4px;}
        QSpinBox::up-button, QSpinBox::down-button {background:#344353; width:22px;}
        QSpinBox::up-arrow {image:url(:/controls/plus.xpm);width:9px;height:9px;}
        QSpinBox::down-arrow {image:url(:/controls/minus.xpm);width:9px;height:9px;}
        QSpinBox::up-button:hover, QSpinBox::down-button:hover {background:#86d3c4;}
        QScrollArea,QGraphicsView {border:none;}
        QScrollBar:vertical {background:#171c22;width:9px;}
        QScrollBar::handle:vertical {background:#40505c;border-radius:4px;min-height:25px;}
        QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical {height:0;}
        QProgressBar {background:#303943;border:0;border-radius:3px;height:6px;}
        QProgressBar::chunk {background:#7bdfc3;border-radius:3px;}
        QPlainTextEdit {font:12px "Consolas";}
        QToolTip {color:#eaf1f3;background:#26313b;border:1px solid #495d69;padding:5px;}
    )");
    auto* central=new QWidget;
    auto* root=new QVBoxLayout(central);
    root->setContentsMargins(18,14,18,14);
    root->setSpacing(14);
    auto* top=new QHBoxLayout;
    auto* brand=new QLabel("Panorama Studio");
    brand->setObjectName("brand");
    top->addWidget(brand);
    top->addSpacing(10);
    auto* badge=new QLabel("RAW  /  16 BIT");
    badge->setObjectName("badge");
    top->addWidget(badge);
    top->addStretch();
    auto* browse=new QPushButton("JPEG öffnen");
    auto* folder=new QPushButton("Ausgabeordner öffnen");
    top->addWidget(browse);
    top->addWidget(folder);
    root->addLayout(top);
    auto* split=new QSplitter(Qt::Horizontal);
    split->setChildrenCollapsible(false);
    split->setHandleWidth(14);
    root->addWidget(split,1);
    auto* sidebar=new QWidget;
    sidebar->setMinimumWidth(352);
    auto* side=new QVBoxLayout(sidebar);
    side->setContentsMargins(0,0,0,0);
    auto* scroll=new QScrollArea;
    scroll->setWidgetResizable(true);
    settingsPane_=new QWidget;
    scroll->setWidget(settingsPane_);
    auto* settingsRoot=new QVBoxLayout(settingsPane_);
    settingsRoot->setContentsMargins(0,0,4,0);
    settingsRoot->setSpacing(10);
    side->addWidget(scroll);
    split->addWidget(sidebar);
    auto section=[&](QString text) {
        auto* group=new QGroupBox(text);
        auto* form=new QFormLayout(group);
        form->setContentsMargins(0,4,0,0);
        form->setSpacing(8);
        form->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
        settingsRoot->addWidget(group);
        return form;
    };
    auto* source=section("01    Aufnahmen");
    QPushButton *baseButton,*detailButton,*outputButton,*workButton;
    source->addRow("Weitwinkel",directoryPicker("Weitwinkelordner wählen",baseDirectory_,baseButton));
    source->addRow("Tele",directoryPicker("Teleordner wählen",detailDirectory_,detailButton));
    auto* target=section("02    Ausgabe");
    target->addRow("Ziel",directoryPicker("Ausgabeordner wählen",outputDirectory_,outputButton));
    exportName_=new QLineEdit;
    exportName_->setPlaceholderText("Ohne Dateiendung");
    target->addRow("Dateiname",exportName_);
    exportDng_=new QCheckBox("Lineares DNG  ·  16 Bit für Lightroom");
    exportDng_->setToolTip("Nur für RAW-Quellen. Demosaiziert und ohne JPEG-Tonkurve. Maximal 4 GiB.");
    exportBigTiff_=new QCheckBox("BigTIFF  ·  16 Bit verlustfrei");
    exportJpeg_=new QCheckBox("JPEG  ·  Ansicht und Weitergabe");
    viewJpeg_=new QCheckBox("JPEG aufhellen und schärfen");
    target->addRow(exportDng_);
    target->addRow(exportBigTiff_);
    target->addRow(exportJpeg_);
    target->addRow(viewJpeg_);
    auto* settingsForm=section("03    Ausrichtung und Leistung");
    projection_ = new QComboBox;
    for (const Projection current : {Projection::Spherical, Projection::Cylindrical, Projection::Planar}) {
        projection_->addItem(projectionLabel(current));
    }
    projection_->setCurrentIndex(0);
    projection_->setToolTip(QStringLiteral("Kugelprojektion entspricht dem bisherigen Lightroom-Workflow."));
    settingsForm->addRow(QStringLiteral("Projektion:"), projection_);

    jpegQuality_ = new QSpinBox;
    jpegQuality_->setRange(80, 100);
    jpegQuality_->setValue(96);
    jpegQuality_->setToolTip(QStringLiteral("JPEG mit voller Farbauflösung. BigTIFF speichert 16 Bit pro Farbkanal verlustfrei."));
    settingsForm->addRow(QStringLiteral("JPEG-Qualität:"), jpegQuality_);

    memoryBudget_ = new QSpinBox;
    memoryBudget_->setRange(4, 20);
    memoryBudget_->setValue(12);
    memoryBudget_->setSuffix(QStringLiteral(" GB"));
    memoryBudget_->setToolTip(QStringLiteral("Maximaler RAM-Rahmen für RAW-Bildgruppen. Windows und die NVMe-Ausgabe bleiben davon getrennt."));
    settingsForm->addRow(QStringLiteral("RAM-Budget:"), memoryBudget_);

    featureRange_ = new QSpinBox;
    featureRange_->setRange(4, 48);
    featureRange_->setValue(12);
    featureRange_->setToolTip(QStringLiteral("Wie weit die automatische Suche von der vermuteten Reihenfolge abweichen darf."));
    settingsForm->addRow(QStringLiteral("Raster-Suchbereich:"), featureRange_);

    gridColumns_ = new QSpinBox;
    gridColumns_->setRange(0, 1000);
    gridColumns_->setValue(0);
    gridColumns_->setSpecialValueText(QStringLiteral("Automatisch"));
    gridColumns_->setToolTip(QStringLiteral("Automatisch vergleicht auch Bilder aus verschiedenen Reihen. Eine feste Breite aktiviert das manuelle Raster."));
    settingsForm->addRow(QStringLiteral("Rasterspalten:"), gridColumns_);

    qualityAttempts_ = new QSpinBox;
    qualityAttempts_->setRange(1, 3);
    qualityAttempts_->setValue(3);
    qualityAttempts_->setToolTip(QStringLiteral("Anzahl der Versuche bei manueller Rasterbreite oder wenn das gemeinsame Kameramodell nicht stabil ist."));
    settingsForm->addRow(QStringLiteral("Ausrichtungsversuche:"), qualityAttempts_);

    threads_=new QSpinBox;
    int cores=std::max(1,QThread::idealThreadCount());
    threads_->setRange(0,cores);
    threads_->setSpecialValueText(QString("Automatisch (%1)").arg(std::max(1,cores-2)));
    threads_->setToolTip("Parallelität für Bildsuche, RAW-Entwicklung und Kacheln. Automatisch lässt zwei logische Prozessoren frei.");
    settingsForm->addRow("CPU-Threads",threads_);
    auto* advanced=new QPushButton("Weitere Einstellungen");
    advanced->setCheckable(true);
    settingsForm->addRow(advanced);
    settingsForm->addRow("Arbeitsordner",directoryPicker("Ordner für Zwischenkacheln",workDirectory_,workButton));
    auto toggleAdvanced=[=, this](bool show){
        for (auto* widget:{jpegQuality_,featureRange_,qualityAttempts_})
            settingsForm->setRowVisible(widget,show);
        settingsForm->setRowVisible(workDirectory_->parentWidget(),show);
        advanced->setText(show ? "Weniger Einstellungen" : "Weitere Einstellungen");
    };
    connect(advanced,&QPushButton::toggled,this,toggleAdvanced);
    toggleAdvanced(false);
    settingsRoot->addStretch();
    auto* actions=new QHBoxLayout;
    startButton_=new QPushButton("Panorama erstellen");
    startButton_->setObjectName("primary");
    cancelButton_=new QPushButton("Abbrechen");
    cancelButton_->setEnabled(false);
    actions->addWidget(startButton_,1);
    actions->addWidget(cancelButton_);
    side->addLayout(actions);
    auto* workspace=new QWidget;
    auto* display=new QVBoxLayout(workspace);
    display->setContentsMargins(0,0,0,0);
    display->setSpacing(10);
    auto* tools=new QHBoxLayout;
    imageName_=new QLabel("Vorschau");
    imageName_->setMinimumWidth(80);
    imageName_->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Preferred);
    tools->addWidget(imageName_,1);
    auto* fit=new QPushButton("Einpassen");
    auto* actual=new QPushButton("100 %");
    auto* protocol=new QPushButton("Protokoll");
    protocol->setCheckable(true);
    tools->addWidget(fit);
    tools->addWidget(actual);
    tools->addWidget(protocol);
    display->addLayout(tools);
    preview_=new ZoomablePreview;
    preview_->setMinimumSize(320,180);
    preview_->setPreview({});
    display->addWidget(preview_,1);
    auto* hint=new QLabel("Mausrad zum Zoomen    ·    Ziehen zum Verschieben    ·    Doppelklick für Gesamtansicht");
    hint->setObjectName("sub");
    hint->setWordWrap(true);
    display->addWidget(hint);
    log_=new QPlainTextEdit;
    log_->setReadOnly(true);
    log_->setMaximumBlockCount(3000);
    log_->setFixedHeight(146);
    log_->hide();
    display->addWidget(log_);
    auto* status=new QHBoxLayout;
    phase_=new QLabel("Bereit");
    phase_->setObjectName("phase");
    elapsed_=new QLabel("00:00");
    elapsed_->setObjectName("sub");
    status->addWidget(phase_);
    status->addStretch();
    status->addWidget(elapsed_);
    display->addLayout(status);
    progressBar_=new QProgressBar;
    progressBar_->setFixedHeight(6);
    progressBar_->setTextVisible(false);
    progressBar_->setValue(0);
    display->addWidget(progressBar_);
    qualitySummary_=new QLabel("Bildordner und Ausgabe auswählen. Die Originale bleiben unverändert.");
    qualitySummary_->setObjectName("sub");
    qualitySummary_->setWordWrap(true);
    display->addWidget(qualitySummary_);
    split->addWidget(workspace);
    split->setStretchFactor(0,0);
    split->setStretchFactor(1,1);
    split->setSizes({386,920});
    setCentralWidget(central);
    timer_=new QTimer(this);
    connect(timer_,&QTimer::timeout,this,[this] {
        auto seconds=clock_.elapsed()/1000;
        elapsed_->setText(QString("%1:%2").arg(seconds/60,2,10,QChar('0')).arg(seconds%60,2,10,QChar('0')));
    });
    connect(exportJpeg_,&QCheckBox::toggled,viewJpeg_,&QWidget::setEnabled);
    connect(exportJpeg_,&QCheckBox::toggled,jpegQuality_,&QWidget::setEnabled);
    connect(fit,&QPushButton::clicked,preview_,&ZoomablePreview::fitPreview);
    auto* actualShortcut=new QShortcut(QKeySequence(Qt::Key_1),preview_);
    actualShortcut->setContext(Qt::WidgetShortcut);
    connect(actualShortcut,&QShortcut::activated,actual,&QPushButton::click);
    connect(actual,&QPushButton::clicked,this,[this] {
        if(reduced_) showPreview(previewPath_);
        preview_->actualSize();
    });
    connect(protocol,&QPushButton::toggled,log_,&QWidget::setVisible);
    connect(folder,&QPushButton::clicked,this,[this] {
        if(!QDesktopServices::openUrl(QUrl::fromLocalFile(outputDirectory_->text())))
            appendLog("Ausgabeordner konnte nicht geöffnet werden.");
    });
    connect(browse,&QPushButton::clicked,this,[this] {
        auto file=QFileDialog::getOpenFileName(this,"JPEG öffnen",outputDirectory_->text(),"JPEG (*.jpg *.jpeg)");
        if(!file.isEmpty()) showPreview(file);
    });
    connect(baseButton, &QPushButton::clicked, this, &MainWindow::chooseBaseDirectory);
    connect(detailButton, &QPushButton::clicked, this, &MainWindow::chooseDetailDirectory);
    connect(workButton, &QPushButton::clicked, this, &MainWindow::chooseWorkDirectory);
    connect(outputButton, &QPushButton::clicked, this, &MainWindow::chooseOutputDirectory);
    connect(startButton_, &QPushButton::clicked, this, &MainWindow::startRendering);
    connect(cancelButton_, &QPushButton::clicked, this, &MainWindow::cancelRendering);
    restoreForm();
    auto previous=QSettings().value("lastPreview").toString();
    if(!QFileInfo::exists(previous)) {
        auto files=QDir(outputDirectory_->text()).entryInfoList({"*.jpg","*.jpeg"},QDir::Files,QDir::Time);
        if(!files.empty()) previous=files.front().absoluteFilePath();
    }
    if(!previous.isEmpty() && QFileInfo::exists(previous))
        QTimer::singleShot(0,this,[this,previous]{showPreview(previous,true);});
}

MainWindow::~MainWindow() {
    if (worker_) {
        worker_->requestCancel();
    }
    if (workerThread_) {
        workerThread_->quit();
        workerThread_->wait();
    }
}

void MainWindow::chooseBaseDirectory() {
    const QString selected = QFileDialog::getExistingDirectory(this, QStringLiteral("Weitwinkel-Ordner wählen"), baseDirectory_->text());
    if (!selected.isEmpty()) {
        baseDirectory_->setText(selected);
    }
}

void MainWindow::chooseDetailDirectory() {
    const QString selected = QFileDialog::getExistingDirectory(this, QStringLiteral("Tele-Raster-Ordner wählen"), detailDirectory_->text());
    if (!selected.isEmpty()) {
        detailDirectory_->setText(selected);
    }
}

void MainWindow::chooseWorkDirectory() {
    const QString selected = QFileDialog::getExistingDirectory(this, QStringLiteral("Arbeitsordner wählen"), workDirectory_->text());
    if (!selected.isEmpty()) {
        workDirectory_->setText(selected);
    }
}

void MainWindow::chooseOutputDirectory() {
    const QString selected = QFileDialog::getExistingDirectory(this, QStringLiteral("Ausgabeordner wählen"), outputDirectory_->text());
    if (!selected.isEmpty()) {
        outputDirectory_->setText(selected);
    }
}

PanoramaProject MainWindow::projectFromForm() const {
    PanoramaProject project;
    project.baseDirectory = std::filesystem::path(baseDirectory_->text().toStdWString());
    project.detailDirectory = std::filesystem::path(detailDirectory_->text().toStdWString());
    project.workDirectory = std::filesystem::path(workDirectory_->text().toStdWString());
    project.outputDirectory = std::filesystem::path(outputDirectory_->text().toStdWString());
    project.exportName = exportName_->text().trimmed().toStdString();
    project.settings.projection = projectionFromIndex(projection_->currentIndex());
    project.settings.jpegQuality = jpegQuality_->value();
    project.settings.memoryBudgetGiB = memoryBudget_->value();
    project.settings.featureRange = featureRange_->value();
    project.settings.gridColumns = gridColumns_->value();
    project.settings.maxQualityAttempts = qualityAttempts_->value();
    project.settings.exportDng=exportDng_->isChecked();
    project.settings.threads=threads_->value();
    project.settings.exportBigTiff = exportBigTiff_->isChecked();
    project.settings.viewJpeg = viewJpeg_->isChecked();
    project.settings.exportJpeg = exportJpeg_->isChecked();
    return project;
}

void MainWindow::startRendering() {
    PanoramaProject project = projectFromForm();
    if (project.baseDirectory.empty() || project.detailDirectory.empty() || project.workDirectory.empty() || project.outputDirectory.empty()) {
        QMessageBox::warning(this, QStringLiteral("Fehlende Ordner"), QStringLiteral("Bitte wähle alle vier Ordner aus."));
        return;
    }
    if (project.exportName.empty()) {
        QMessageBox::warning(this, QStringLiteral("Fehlender Dateiname"), QStringLiteral("Bitte vergebe einen Dateinamen für den Export."));
        return;
    }
    if (!project.settings.exportDng && !project.settings.exportBigTiff && !project.settings.exportJpeg) {
        QMessageBox::warning(this, QStringLiteral("Keine Ausgabe"), QStringLiteral("Wähle DNG, BigTIFF oder JPEG als Ausgabe."));
        return;
    }

    if (workerThread_) return;
    if (QFileInfo(exportName_->text()).fileName()!=exportName_->text()) {
        QMessageBox::warning(this,"Dateiname","Bitte nur den Namen ohne Ordner eingeben.");
        return;
    }
    QStringList existing;
    const auto check=[&](bool enabled,QString suffix) {
        auto name=exportName_->text().trimmed()+suffix;
        if(enabled && QFileInfo::exists(QDir(outputDirectory_->text()).filePath(name))) existing<<name;
    };
    check(project.settings.exportDng,".dng");
    check(project.settings.exportBigTiff,".tif");
    check(project.settings.exportJpeg,".jpg");
    if(!existing.empty() && QMessageBox::question(this,"Export ersetzen?",
        "Vorhandene Dateien ersetzen?\n"+existing.join("\n"),QMessageBox::Yes|QMessageBox::No,QMessageBox::No)!=QMessageBox::Yes) return;
    rememberForm();
    log_->clear();
    appendLog(QStringLiteral("Start: %1").arg(QDateTime::currentDateTime().toString(Qt::ISODate)));
    qualitySummary_->setText(QStringLiteral("Analyse und Qualitätsprüfung laufen. Das RAM-Budget beträgt %1 GB.").arg(project.settings.memoryBudgetGiB));
    setRunning(true);
    workerThread_ = new QThread(this);
    worker_ = new PanoramaWorker(std::move(project));
    worker_->moveToThread(workerThread_);
    connect(workerThread_, &QThread::started, worker_, &PanoramaWorker::run);
    connect(worker_, &PanoramaWorker::progress, this, &MainWindow::updateProgress);
    connect(worker_, &PanoramaWorker::completed, this, &MainWindow::renderingFinished);
    connect(worker_, &PanoramaWorker::failed, this, &MainWindow::renderingFailed);
    connect(worker_, &PanoramaWorker::completed, workerThread_, &QThread::quit);
    connect(worker_, &PanoramaWorker::failed, workerThread_, &QThread::quit);
    connect(workerThread_, &QThread::finished, worker_, &QObject::deleteLater);
    connect(workerThread_, &QThread::finished, workerThread_, &QObject::deleteLater);
    connect(workerThread_, &QThread::finished, this, [this]() {
        worker_ = nullptr;
        workerThread_ = nullptr;
    });
    workerThread_->start();
}

void MainWindow::cancelRendering() {
    if (worker_) {
        worker_->requestCancel();
        appendLog(QStringLiteral("Abbruch wird nach der aktuellen Kachel ausgeführt."));
        cancelButton_->setEnabled(false);
    }
}

void MainWindow::updateProgress(const QString& phase, const QString& message, const int completed, const int total) {
    if (total > 0) {
        progressBar_->setRange(0, total);
        progressBar_->setValue(completed);
    } else {
        progressBar_->setRange(0, 0);
    }
    if (phase!="Bericht") {
        phase_->setText(total>0 ? QString("%1    %2 / %3").arg(phase).arg(completed).arg(total) : phase);
        qualitySummary_->setText(message);
    }
    appendLog(phase + QStringLiteral(": ") + message);
}

void MainWindow::renderingFinished(const QString& summary, const QString& previewPath) {
    setRunning(false);
    appendLog(summary);
    showPreview(previewPath);
    phase_->setText("Export abgeschlossen");
    qualitySummary_->setText(summary.section('\n',0,0));
    progressBar_->setValue(1);
    QSettings().setValue("lastPreview",previewPath);
    QMessageBox::information(this, QStringLiteral("Panorama fertig"), summary);
}

void MainWindow::renderingFailed(const QString& error) {
    setRunning(false);
    phase_->setText("Verarbeitung beendet");
    appendLog(QStringLiteral("Fehler: ") + error);
    qualitySummary_->setText(QStringLiteral("Verarbeitung abgebrochen: ") + error);
    QMessageBox::critical(this, QStringLiteral("Panorama nicht erstellt"), error);
}

void MainWindow::setRunning(const bool running) {
    settingsPane_->setEnabled(!running);
    if(running) {
        clock_.start();
        timer_->start(500);
        phase_->setText("Vorbereiten");
    } else timer_->stop();
    startButton_->setEnabled(!running);
    cancelButton_->setEnabled(running);
    progressBar_->setRange(0, 1);
    progressBar_->setValue(0);
}

void MainWindow::appendLog(const QString& message) {
    log_->appendPlainText(QDateTime::currentDateTime().toString(QStringLiteral("HH:mm:ss ")) + message);
}

void MainWindow::showPreview(const QString& path, bool overview) {
    QImageReader reader(path);
    const auto size = reader.size();
    QPixmap pixmap;
    if (!overview && size.isValid() && qint64(size.width()) * size.height() <= 300000000 &&
        size.width() <= 32767 && size.height() <= 32767) {
        // Qt's default allocation limit is too small for a full panorama.
        // Decode our own export at native resolution without changing global limits.
        try {
            const auto pixels = cv::imread(path.toStdString(), cv::IMREAD_COLOR);
            if (!pixels.empty()) {
                QImage view(pixels.data, pixels.cols, pixels.rows, pixels.step, QImage::Format_BGR888);
                pixmap = QPixmap::fromImage(view);
            }
        } catch (const std::exception&) {
            // Fall through to the bounded overview.
        }
    }
    if (pixmap.isNull() && size.isValid()) {
        auto target=size;
        if(target.width()>6000 || target.height()>3200) target.scale(6000,3200,Qt::KeepAspectRatio);
        reader.setScaledSize(target);
        pixmap = QPixmap::fromImage(reader.read());
        appendLog(QStringLiteral("Verkleinerte Übersicht. Für Originalpixel bitte den Export öffnen."));
    }
    if (pixmap.isNull()) {
        appendLog(QStringLiteral("Vorschau konnte nicht geladen werden: ") + path);
        return;
    }
    previewPath_=path;
    reduced_=size!=pixmap.size();
    imageName_->setText(QString("%1   ·   %2 × %3%4").arg(QFileInfo(path).fileName())
        .arg(size.width()).arg(size.height()).arg(reduced_ ? "   ·   Übersicht" : ""));
    imageName_->setToolTip(path);
    preview_->setPreview(pixmap);
}

void MainWindow::rememberForm() {
    QSettings settings;
    settings.setValue(QStringLiteral("baseDirectory"), baseDirectory_->text());
    settings.setValue(QStringLiteral("detailDirectory"), detailDirectory_->text());
    settings.setValue(QStringLiteral("workDirectory"), workDirectory_->text());
    settings.setValue(QStringLiteral("outputDirectory"), outputDirectory_->text());
    settings.setValue(QStringLiteral("exportName"), exportName_->text());
    settings.setValue(QStringLiteral("projection"), projection_->currentIndex());
    settings.setValue(QStringLiteral("jpegQuality"), jpegQuality_->value());
    settings.setValue(QStringLiteral("memoryBudgetGiB"), memoryBudget_->value());
    settings.setValue(QStringLiteral("featureRange"), featureRange_->value());
    settings.setValue(QStringLiteral("gridColumns"), gridColumns_->value());
    settings.setValue(QStringLiteral("qualityAttempts"), qualityAttempts_->value());
    settings.setValue("threads",threads_->value());
    settings.setValue("exportDng",exportDng_->isChecked());
    settings.setValue(QStringLiteral("exportBigTiff"), exportBigTiff_->isChecked());
    settings.setValue(QStringLiteral("viewJpeg"), viewJpeg_->isChecked());
    settings.setValue(QStringLiteral("exportJpeg"), exportJpeg_->isChecked());
}

void MainWindow::restoreForm() {
    QSettings settings;
    baseDirectory_->setText(settings.value(QStringLiteral("baseDirectory"), QDir::current().filePath(QStringLiteral("Pan1_Grob"))).toString());
    detailDirectory_->setText(settings.value(QStringLiteral("detailDirectory"), QDir::current().filePath(QStringLiteral("Pan1_Fein"))).toString());
    workDirectory_->setText(settings.value(QStringLiteral("workDirectory"), defaultProjectDirectory(QStringLiteral("work/current"))).toString());
    outputDirectory_->setText(settings.value(QStringLiteral("outputDirectory"), defaultProjectDirectory(QStringLiteral("exports"))).toString());
    exportName_->setText(settings.value(QStringLiteral("exportName"), QStringLiteral("panorama")).toString());
    projection_->setCurrentIndex(settings.value(QStringLiteral("projection"), indexFromProjection(Projection::Spherical)).toInt());
    jpegQuality_->setValue(settings.value(QStringLiteral("jpegQuality"), 96).toInt());
    memoryBudget_->setValue(settings.value(QStringLiteral("memoryBudgetGiB"), 12).toInt());
    featureRange_->setValue(settings.value(QStringLiteral("featureRange"), 12).toInt());
    gridColumns_->setValue(settings.value(QStringLiteral("gridColumns"), 0).toInt());
    qualityAttempts_->setValue(settings.value(QStringLiteral("qualityAttempts"), 3).toInt());
    threads_->setValue(settings.value("threads",0).toInt());
    exportDng_->setChecked(settings.value("exportDng",false).toBool());
    exportBigTiff_->setChecked(settings.value(QStringLiteral("exportBigTiff"), true).toBool());
    viewJpeg_->setChecked(settings.value(QStringLiteral("viewJpeg"), false).toBool());
    exportJpeg_->setChecked(settings.value(QStringLiteral("exportJpeg"), true).toBool());
}

} // namespace panorama
