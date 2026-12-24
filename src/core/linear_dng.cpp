#include "core/linear_dng.hpp"
#include <opencv2/imgproc.hpp>

namespace panorama {
namespace {
void require(bool ok) {
    if (!ok) throw EngineError("DNG konnte nicht vollständig geschrieben werden.");
}
}

void LinearDng::validateSize(int w, int h, int tile) {
    if(tile<16 || tile%16!=0 || tile>16384) throw EngineError("Ungültige DNG-Kachelgröße.");
    const auto count = ((uint64_t(w)+tile-1)/tile)*((uint64_t(h)+tile-1)/tile);
    if (w<=0 || h<=0 || count > (0xffffffffULL-4194304ULL)/(6ULL*tile*tile+8))
        throw EngineError("Das lineare DNG überschreitet die 4-GiB-Grenze. Bitte BigTIFF verwenden.");
}

LinearDng::LinearDng(const fs::path& path,int width,int height,int tile,const cv::Mat& preview)
    : tile_(tile) {
    validateSize(width,height,tile);
    file_.reset(TIFFOpenW(path.c_str(),"wl"));
    auto* f=file_.get();
    require(f && !preview.empty());
    auto set=[&](uint32_t tag,auto... args){require(TIFFSetField(f,tag,args...)==1);};
    auto image=[&](int w,int h,int bits,int photo,int reduced) {
        set(TIFFTAG_SUBFILETYPE,uint32_t(reduced));
        set(TIFFTAG_IMAGEWIDTH,w);
        set(TIFFTAG_IMAGELENGTH,h);
        set(TIFFTAG_BITSPERSAMPLE,bits);
        set(TIFFTAG_SAMPLESPERPIXEL,3);
        set(TIFFTAG_COMPRESSION,COMPRESSION_NONE);
        set(TIFFTAG_PHOTOMETRIC,photo);
        set(TIFFTAG_PLANARCONFIG,PLANARCONFIG_CONTIG);
        set(TIFFTAG_ORIENTATION,ORIENTATION_TOPLEFT);
    };
    cv::Mat thumb;
    double scale=std::min(1.,512./std::max(preview.cols,preview.rows));
    cv::resize(preview,thumb,{},scale,scale,cv::INTER_AREA);
    cv::cvtColor(thumb,thumb,cv::COLOR_BGR2RGB);
    image(thumb.cols,thumb.rows,8,PHOTOMETRIC_RGB,1);
    set(TIFFTAG_ROWSPERSTRIP,thumb.rows);
    uint8_t version[]={1,4,0,0}, back[]={1,1,0,0};
    set(TIFFTAG_DNGVERSION,version);
    set(TIFFTAG_DNGBACKWARDVERSION,back);
    set(TIFFTAG_MAKE,"Panorama Studio");
    set(TIFFTAG_MODEL,"Linear Panorama");
    set(TIFFTAG_UNIQUECAMERAMODEL,"Panorama Studio Linear Panorama");
    set(TIFFTAG_SOFTWARE,"Panorama Studio");
    // XYZ D50 -> linear ProPhoto RGB. LibRaw has already applied shot WB.
    float matrix[]={1.3459433f,-.2556075f,-.0511118f,
                    -.5445989f,1.5081673f,.0205351f, 0.f,0.f,1.2118128f};
    float neutral[]={1.f,1.f,1.f};
    set(TIFFTAG_CALIBRATIONILLUMINANT1,23);
    set(TIFFTAG_COLORMATRIX1,9,matrix);
    set(TIFFTAG_ASSHOTNEUTRAL,3,neutral);
    uint64_t offset=0;
    set(TIFFTAG_SUBIFD,1,&offset);
    require(TIFFWriteEncodedStrip(f,0,thumb.data,thumb.total()*3)>0);
    require(TIFFWriteDirectory(f)==1);

    image(width,height,16,34892,0); // DNG LinearRaw
    set(TIFFTAG_TILEWIDTH,tile);
    set(TIFFTAG_TILELENGTH,tile);
    uint32_t white[]={65535,65535,65535};
    set(TIFFTAG_WHITELEVEL,3,white);
}

void LinearDng::write(int x,int y,const cv::Mat& bgr) {
    cv::Mat rgb(tile_,tile_,CV_16UC3,cv::Scalar::all(0));
    cv::cvtColor(bgr,rgb(cv::Rect(0,0,bgr.cols,bgr.rows)),cv::COLOR_BGR2RGB);
    auto* f=file_.get();
    require(TIFFWriteEncodedTile(f,TIFFComputeTile(f,x*tile_,y*tile_,0,0),
                                 rgb.data,rgb.total()*rgb.elemSize())>0);
}

void LinearDng::finish() {
    require(TIFFWriteDirectory(file_.get())==1 && TIFFFlush(file_.get())==1);
    file_.reset();
}
} // namespace panorama
