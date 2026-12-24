#include "ui/zoomable_preview.hpp"

#include <QGraphicsPixmapItem>
#include <QGraphicsTextItem>
#include <QGraphicsScene>
#include <QMouseEvent>
#include <QPixmap>

#include <QResizeEvent>
#include <QWheelEvent>

namespace panorama {

ZoomablePreview::ZoomablePreview(QWidget* parent)
    : QGraphicsView(parent), scene_(new QGraphicsScene(this)) {
    setScene(scene_);

    setDragMode(QGraphicsView::ScrollHandDrag);
    setTransformationAnchor(QGraphicsView::AnchorUnderMouse);
    setResizeAnchor(QGraphicsView::AnchorUnderMouse);
    setRenderHint(QPainter::SmoothPixmapTransform, true);
    setBackgroundBrush(QColor(13, 16, 20));
    setToolTip(QStringLiteral("Mausrad: Zoomen · Linke Maustaste: Verschieben · Doppelklick: Gesamtansicht"));
}

void ZoomablePreview::setPreview(const QPixmap& pixmap) {
    original_=pixmap;
    scene_->clear();
    item_ = nullptr;
    userZoomed_ = false;
    if (pixmap.isNull()) {
        auto* hint=scene_->addText(QStringLiteral("Panorama erstellen oder JPEG öffnen"));
        hint->setDefaultTextColor(QColor("#9aadb8"));
        scene_->setSceneRect(hint->boundingRect());
        return;
    }
    item_ = scene_->addPixmap(pixmap);
    scene_->setSceneRect(item_->boundingRect());
    fitPreview();
}

void ZoomablePreview::wheelEvent(QWheelEvent* event) {
    if (item_ == nullptr || event->angleDelta().y() == 0) {
        QGraphicsView::wheelEvent(event);
        return;
    }

    const qreal factor = event->angleDelta().y() > 0 ? 1.2 : 1.0 / 1.2;
    const qreal nextScale = transform().m11() * factor;
    if (nextScale >= 0.02 && nextScale <= 32.0) {
        scale(factor, factor);
        updateResolution();
        userZoomed_ = true;
    }
    event->accept();
}

void ZoomablePreview::mouseDoubleClickEvent(QMouseEvent* event) {
    if (event->button() == Qt::LeftButton) {
        userZoomed_ = false;
        fitPreview();
        event->accept();
        return;
    }
    QGraphicsView::mouseDoubleClickEvent(event);
}

void ZoomablePreview::resizeEvent(QResizeEvent* event) {
    QGraphicsView::resizeEvent(event);
    if (!userZoomed_) {
        fitPreview();
    }
}

void ZoomablePreview::actualSize() {
    if (!item_) return;
    auto center=mapToScene(viewport()->rect().center());
    resetTransform();
    scale(1.0/devicePixelRatioF(),1.0/devicePixelRatioF());
    updateResolution();
    centerOn(center);
    userZoomed_=true;
}

void ZoomablePreview::fitPreview() {
    userZoomed_=false;
    if (item_ == nullptr || viewport()->width() <= 0 || viewport()->height() <= 0) {
        return;
    }
    resetTransform();
    fitInView(scene_->sceneRect(), Qt::KeepAspectRatio);
    updateResolution();
    centerOn(scene_->sceneRect().center());
}

void ZoomablePreview::updateResolution() {
    // Smooth prefiltering prevents aliasing when a 195 MP panorama is fitted.
    const auto factor=transform().m11()*devicePixelRatioF();
    if(factor>=.5) {
        item_->setPixmap(original_);
        item_->setScale(1.);
    } else {
        const int width=std::max(1,qRound(original_.width()*factor));
        if(item_->pixmap().width()==width) return;
        item_->setPixmap(original_.scaledToWidth(width,Qt::SmoothTransformation));
        item_->setScale(qreal(original_.width())/width);
    }
}

} // namespace panorama
