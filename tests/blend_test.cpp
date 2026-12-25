#include "core/tile_blend.hpp"
#include <fstream>
#include <iostream>

using namespace panorama;

Contribution save(const fs::path& path, const cv::Mat& img, bool detail = true) {
    std::ofstream file(path,std::ios::binary);
    int shape[] = {img.cols,img.rows};
    file.write(reinterpret_cast<char*>(shape),sizeof(shape));
    for(int row=0; row<img.rows; ++row)
        file.write(reinterpret_cast<const char*>(img.ptr(row)),img.cols*img.elemSize());
    if(!file) throw EngineError("test tile write failed");
    return {path,detail,0,0};
}

int main() {
    if(fs::exists("a.tile") || fs::exists("b.tile")) throw EngineError("test files already exist");
    // One seam crosses two tiles and their shared boundary. Processing the
    // tiles separately must reproduce a single larger blend down to rounding.
    constexpr int width=512, height=243, split=256;
    cv::Mat a(height+2*kHalo,width+2*kHalo,CV_16UC4);
    cv::Mat b(a.size(),a.type());
    cv::Mat base(a.size(),a.type(),cv::Scalar(500,500,500,65535));
    for(int y=0;y<a.rows;++y) for(int x=0;x<a.cols;++x) {
        const int boundary=split+kHalo+(y-180)/2;
        const int value=30000+((x+y)%2)*1000;
        a.at<cv::Vec4w>(y,x)=cv::Vec4w(value,35000,60000,x<boundary?65535:0);
        b.at<cv::Vec4w>(y,x)=cv::Vec4w(value+3000,35000,60000,x>=boundary?65535:0);
    }
    auto blend=[&](int origin,int w,cv::Mat* view=nullptr) {
        cv::Rect roi(origin,0,w+2*kHalo,a.rows);
        TileStatistics stats;
        auto tile=compositeTile({save("a.tile",a(roi)),save("b.tile",b(roi))},w,height,stats,view);
        if(stats.detailPixels!=w*height || stats.uncoveredPixels) throw EngineError("coverage");
        return tile;
    };
    cv::Mat all=blend(0,width), paired;
    cv::hconcat(blend(0,split),blend(split,width-split),paired);
    auto difference=cv::norm(all,paired,cv::NORM_INF);
    std::cout<<"Maximum tile delta: "<<difference<<std::endl;
    if(difference>1) return 1;
    cv::Mat view,left,right,joined;
    auto master=blend(0,width,&view);
    blend(0,split,&left);
    blend(split,width-split,&right);
    cv::hconcat(left,right,joined);
    std::cout<<"Maximum view delta: "<<cv::norm(view,joined,cv::NORM_INF)<<std::endl;
    if(cv::norm(view,joined,cv::NORM_INF)>1 || cv::norm(master,all,cv::NORM_INF)!=0 ||
       cv::norm(view,all,cv::NORM_INF)==0) return 3;
    // Very low weights still represent unmodified tele samples. Only zero
    // coverage permits fallback to the base.
    a.setTo(cv::Scalar(32100,35000,60000,1));
    a.at<cv::Vec4w>(kHalo+7,kHalo+4)[3]=0;
    TileStatistics stats;
    auto tile=compositeTile({save("a.tile",a),save("b.tile",base,false)},width,height,stats);
    if(stats.basePixels!=1 || stats.uncoveredPixels || tile.at<cv::Vec3w>(7,4)[0]!=500 ||
       tile.at<cv::Vec3w>(7,5)!=cv::Vec3w(32100,35000,60000)) return 2;
    // Exporting a companion JPEG must keep the display lift out of the DNG.
    cv::Mat raw1,raw2;
    const auto files=std::vector<Contribution>{save("a.tile",a),save("b.tile",base,false)};
    auto normal=compositeTile(files,width,height,stats,nullptr,&raw1);
    auto lifted=compositeTile(files,width,height,stats,nullptr,&raw2,6.);
    if(cv::norm(raw1,raw2,cv::NORM_INF)!=0 || raw2.at<cv::Vec3w>(7,4)[0]!=500 ||
       lifted.at<cv::Vec3w>(7,4)[0]<=normal.at<cv::Vec3w>(7,4)[0] ||
       lifted.at<cv::Vec3w>(7,5)[0]<=normal.at<cv::Vec3w>(7,5)[0]) return 4;
    fs::remove("a.tile");
    fs::remove("b.tile");
}
