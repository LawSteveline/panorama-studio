#include "core/lens_alignment.hpp"
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <iostream>

int main() {
    // A repeatable rotation-only camera sweep with a blank, unrelated frame.
    constexpr double focal=1450.;
    const cv::Matx33d k(focal,0,319.5, 0,focal,239.5, 0,0,1);
    cv::Mat texture(480,640,CV_8UC3);
    cv::RNG rng(87);
    rng.fill(texture,cv::RNG::UNIFORM,0,255);
    cv::GaussianBlur(texture,texture,{5,5},1.1);
    std::vector<cv::Mat> frames;
    for(double angle:{.099,-.101,0.}) {
        const double c=std::cos(angle),s=std::sin(angle);
        const cv::Matx33d rotation(c,0,s, 0,1,0, -s,0,c);
        cv::Mat frame;
        cv::warpPerspective(texture,frame,k*rotation*k.inv(),texture.size());
        frames.push_back(frame);
    }
    frames.push_back(cv::Mat::zeros(texture.size(),texture.type()));
    std::atomic_bool cancel(false);
    auto fit=panorama::alignLens(frames,focal,{},cancel);
    std::cout<<"Connected: "<<fit.indices.size()<<" points: "<<fit.controls
             <<" median: "<<fit.medianError<<" p90: "<<fit.p90Error<<std::endl;
    if(fit.indices!=std::vector<int>{0,1,2} || fit.controls<100 || fit.p90Error>.8) return 1;
    auto first=fit.rotations[0].col(2), second=fit.rotations[1].col(2);
    const auto distance=std::acos(first.dot(second));
    if(!std::isfinite(distance) || std::abs(distance-.2)>.01) return 2;
}
