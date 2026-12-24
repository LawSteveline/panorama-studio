#pragma once

#include <QGraphicsView>
#include <QPixmap>

class QGraphicsPixmapItem;
class QGraphicsScene;
class QPixmap;

namespace panorama {

class ZoomablePreview final : public QGraphicsView {
public:
    explicit ZoomablePreview(QWidget* parent = nullptr);

    void actualSize();
    void fitPreview();
    void setPreview(const QPixmap& pixmap);

protected:
    void wheelEvent(QWheelEvent* event) override;
    void mouseDoubleClickEvent(QMouseEvent* event) override;
    void resizeEvent(QResizeEvent* event) override;

private:

    QGraphicsScene* scene_ = nullptr;
    QGraphicsPixmapItem* item_ = nullptr;
    QPixmap original_;
    void updateResolution();
    bool userZoomed_ = false;
};

} // namespace panorama
