#include "core/exposure_balance.hpp"
#include <opencv2/imgproc.hpp>
#include <iostream>

using namespace panorama;

int main() {
    std::vector<SourceImage> input(3);
    for(auto& image:input) {
        image.camera="Test camera";
        image.iso=100;
        image.shutter=.125;
        image.aperture=32;
        image.whiteBalance={2.f,1.f,1.3f,1.f};
    }
    const std::vector<int> connected{0,1,2};
    if(!planExposure(input,connected).empty() || input[0].balance.enabled) return 1;
    input[1].iso=400;
    input[2].iso=4000;
    input[2].whiteBalance[0]=2.4f;
    std::cout<<planExposure(input,connected)<<std::endl;
    if(input[2].balance.neutral[0]!=2.f || std::abs(input[2].balance.scale-.025)>1e-8) return 2;
    std::vector<RawBalance> settings;
    std::vector<cv::UMat> frames(3),masks(3);
    std::vector<cv::Point> corners{{0,0},{64,0},{128,0}};
    // The last camera's measured gain differs from EXIF. Only the middle
    // picture links the first and last. One clipped patch has no alternative.
    const int level[]={1100,4400,48000};
    for(int i=0;i<3;++i) {
        settings.push_back(input[i].balance);
        cv::Mat frame(96,128,CV_16UC3,cv::Scalar::all(level[i]));
        if(i==2) {
            frame(cv::Rect(20,18,16,16)).setTo(cv::Scalar::all(65535));
            frame(cv::Rect(98,18,16,16)).setTo(cv::Scalar::all(65535));
        }
        frame.copyTo(frames[i]);
        masks[i].create(frame.size(),CV_8U);
        masks[i].setTo(255);
    }
    const std::atomic_bool cancelled=false;
    const auto stats=balanceOverlaps(frames,masks,corners,settings,cancelled);
    if(stats.pairs!=2 || stats.after>.02 || stats.clippedAvoided!=256) return 3;
    if(masks[2].getMat(cv::ACCESS_READ).at<uchar>(20,101)!=255) return 4;
    int reference=frames[0].getMat(cv::ACCESS_READ).at<cv::Vec3b>(4,4)[0];
    for(int i=0;i<3;++i) {
        auto actual=frames[i].getMat(cv::ACCESS_READ).at<cv::Vec3b>(4,4)[0];
        if(std::abs(actual-reference)>1) return 5;
        cv::Mat linear(2,2,CV_16UC3,cv::Scalar::all(level[i]));
        applyRawBalance(linear,settings[i],true);
        if(std::abs(linear.at<cv::Vec3w>(0,0)[0]-1100)>55) return 6;
    }
    for(auto& s:input) {s.balance={}; s.iso=100;}
    input[1].shutter=.25;
    input[1].aperture=16;
    planExposure(input,connected);
    if(std::abs(input[1].balance.scale-.125)>1e-8) return 7;
    return 0;
}
