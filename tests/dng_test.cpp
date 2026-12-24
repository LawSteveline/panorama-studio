#include "core/linear_dng.hpp"
#include <libraw/libraw.h>
#include <iostream>

int main(int argc,char** argv){
    using namespace panorama;
    const fs::path file=argc>1 ? argv[1] : "rgb-test.dng";
    if(argc==1) {
        if(fs::exists(file))return 1;
        cv::Mat preview(100,160,CV_8UC3,cv::Scalar::all(100));
        LinearDng dng(file,635,475,256,preview);
        for(int y=0;y<2;++y) for(int x=0;x<3;++x) {
            cv::Mat bgr(std::min(256,475-y*256),std::min(256,635-x*256),CV_16UC3,
                        cv::Scalar(7000,15000,23000+x));
            dng.write(x,y,bgr);
        }
        dng.finish();
    }
    LibRaw raw;
    int err=raw.open_file(file.string().c_str());
    if(!err)err=raw.unpack();
    if(err){std::cerr<<libraw_strerror(err)<<std::endl;return 2;}
    auto& d=raw.imgdata;
    std::cout<<d.idata.model<<" "<<d.sizes.width<<" x "<<d.sizes.height
             <<" channels "<<d.idata.colors<<" DNG "<<std::hex<<d.idata.dng_version<<std::endl;
    if(!d.idata.dng_version || d.idata.colors!=3 || d.idata.filters!=0)return 3;
    if(argc==1){
        if((!d.rawdata.color3_image && !d.rawdata.color4_image) || d.sizes.width!=635 || d.sizes.height!=475)return 4;
        auto* pixel=d.rawdata.color3_image ? d.rawdata.color3_image[635*475-1] : d.rawdata.color4_image[635*475-1];
        if(pixel[0]!=23002 || pixel[1]!=15000 || pixel[2]!=7000)return 5;
        raw.recycle();
        fs::remove(file);
    }
}
