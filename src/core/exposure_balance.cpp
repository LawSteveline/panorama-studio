#include "core/exposure_balance.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace panorama {
namespace {
double exposure(const SourceImage& s) {
    if (!(s.iso>0 && s.shutter>0 && s.aperture>0)) return 0.;
    const double value=s.iso*s.shutter/(s.aperture*s.aperture);
    return std::isfinite(value) ? value : 0.;
}

double percentile(std::vector<double>& values, double fraction) {
    if(values.empty()) return 0.;
    auto it=values.begin()+size_t((values.size()-1)*fraction);
    std::nth_element(values.begin(),it,values.end());
    return *it;
}

struct Link { int a,b; double difference,weight; };
int peak(cv::Vec3w rgb) { return std::max({rgb[0],rgb[1],rgb[2]}); }
int signal(cv::Vec3w rgb) { return rgb[0]+2*rgb[1]+rgb[2]; }
}

std::string planExposure(std::vector<SourceImage>& sources,const std::vector<int>& connected) {
    if(connected.size()<2) return {};
    const auto& first=sources.at(connected.front());
    if(first.camera.empty()) return {};
    double low=exposure(first),high=low,minIso=first.iso,maxIso=first.iso;
    std::array<std::vector<double>,4> wb;
    for(int id:connected) {
        auto& s=sources.at(id);
        if(s.camera!=first.camera || !exposure(s))
            return "Uneinheitliche Kameras oder fehlende Belichtungsdaten. Nur lokaler Farbabgleich.";
        low=std::min(low,exposure(s));
        high=std::max(high,exposure(s));
        minIso=std::min(minIso,s.iso);
        maxIso=std::max(maxIso,s.iso);
        if(s.whiteBalance[0]>0 && s.whiteBalance[2]>0)
            for(int c=0;c<4;++c) wb[c].push_back(s.whiteBalance[c]);
    }
    const double range=std::log2(high/low);
    // Leave constant-exposure projects on the original rendering path.
    if(range<.2) return {};
    std::array<float,4> neutral{};
    if(!wb[0].empty())
        for(int c=0;c<4;++c) neutral[c]=float(percentile(wb[c],.5));
    for(auto& s:sources) {
        if(s.camera!=first.camera || !exposure(s)) continue;
        auto& b=s.balance;
        b.enabled=true;
        b.neutral=neutral;
        b.scale=low/exposure(s);
        b.lift=std::clamp(std::sqrt(high/low),1.,8.);
    }
    std::ostringstream msg;
    msg<<"Automatischer RAW-Abgleich: ISO "<<minIso<<" bis "<<maxIso<<", "
       <<std::fixed<<std::setprecision(2)<<range<<" EV Differenz. "
       <<(neutral[0]>0 ? "Gemeinsamer Weißabgleich. " : "")
       <<"Für neue Aufnahmen ISO, Zeit, Blende und Weißabgleich fixieren.";
    return msg.str();
}

void applyRawBalance(cv::Mat& samples,const RawBalance& b,bool linear) {
    if(!b.enabled) return;
    CV_Assert(samples.type()==CV_16UC3);
    if(linear) {
        samples.convertTo(samples,CV_16UC3,b.scale);
        return;
    }
    // One monotonic shoulder for the entire sweep, followed by sRGB encoding.
    // Avoid separate auto-brightness or histogram equalisation per photograph.
    std::vector<ushort> lut(65536);
    for(int n=0;n<65536;++n) {
        const double x=std::min(1.,b.scale*n/65535.);
        lut[n]=cv::saturate_cast<ushort>(65535.*displayChannel(x,b.lift));
    }
    cv::parallel_for_(cv::Range(0,samples.rows),[&](cv::Range rows){
        for(int y=rows.start;y<rows.end;++y) {
            auto* p=samples.ptr<ushort>(y);
            for(int x=0;x<3*samples.cols;++x) p[x]=lut[p[x]];
        }
    });
}

ExposureStats balanceOverlaps(std::vector<cv::UMat>& images, std::vector<cv::UMat>& masks,
    const std::vector<cv::Point>& corners,std::vector<RawBalance>& settings,
    const std::atomic_bool& cancel) {
    const int count=int(images.size());
    std::vector<cv::Rect> boxes;
    cv::Rect bounds;
    std::vector<cv::Mat> pixels,valid;
    for(int i=0;i<count;++i) {
        boxes.emplace_back(corners[i],images[i].size());
        bounds|=boxes.back();
        pixels.push_back(images[i].getMat(cv::ACCESS_READ));
        valid.push_back(masks[i].getMat(cv::ACCESS_READ));
    }
    // Median log ratios compare the same scene points, not whole-frame means.
    // Reject shadows and clipped channels before measuring exposure.
    std::vector<Link> links;
    std::vector<double> initial(count);
    for(int i=0;i<count;++i) initial[i]=std::log2(settings[i].scale);
    for(int i=0;i<count;++i) {
        if(cancel) throw EngineError("Abgebrochen");
        for(int j=i+1;j<count;++j) {
            auto overlap=boxes[i]&boxes[j];
            if(overlap.area()<256) continue;
            std::vector<double> delta;
            for(int y=overlap.y;y<overlap.br().y;y+=3) {
                int yi=y-boxes[i].y,yj=y-boxes[j].y;
                auto a=pixels[i].ptr<cv::Vec3w>(yi), b=pixels[j].ptr<cv::Vec3w>(yj);
                auto ma=valid[i].ptr<uchar>(yi), mb=valid[j].ptr<uchar>(yj);
                for(int x=overlap.x;x<overlap.br().x;x+=3) {
                    int u=x-boxes[i].x,v=x-boxes[j].x;
                    if(!ma[u] || !mb[v] || peak(a[u])>60000 || peak(b[v])>60000) continue;
                    int sa=signal(a[u]),sb=signal(b[v]);
                    if(sa<1200 || sb<1200) continue;
                    delta.push_back(std::log2(double(sb)/sa));
                }
            }
            if(delta.size()<48) continue;
            double median=percentile(delta,.5);
            for(double& v:delta) v=std::abs(v-median);
            double mad=percentile(delta,.5);
            if(mad>.30 || std::abs(median-initial[i]+initial[j])>1.5) continue;
            links.push_back({i,j,median,std::min(1.,delta.size()/500.)/(1.+100*mad*mad)});
        }
    }

    // Solve the whole overlap graph in stops. Weak EXIF priors provide an
    // anchor even for isolated or textureless frames. Reweight moving regions.
    cv::Mat1d residual(count,1,0.);
    for(int pass=0;pass<5;++pass) {
        cv::Mat1d system=cv::Mat1d::eye(count,count)*.025, rhs(count,1,0.);
        for(auto e:links) {
            const double d=e.difference-initial[e.a]+initial[e.b];
            const double error=residual(e.a)-residual(e.b)-d;
            const double w=e.weight*(pass==0 ? 1. : std::min(1.,.08/(std::abs(error)+1e-8)));
            system(e.a,e.a)+=w; system(e.b,e.b)+=w;
            system(e.a,e.b)-=w; system(e.b,e.a)-=w;
            rhs(e.a)+=w*d; rhs(e.b)-=w*d;
        }
        if(!cv::solve(system,rhs,residual,cv::DECOMP_CHOLESKY))
            throw EngineError("Der globale Belichtungsabgleich ist fehlgeschlagen.");
    }
    ExposureStats stats;
    std::vector<double> before,after;
    for(int i=0;i<count;++i)
        settings[i].scale=std::exp2(initial[i]+std::clamp(residual(i),-1.,1.));
    for(auto e:links) {
        before.push_back(std::abs(e.difference));
        after.push_back(std::abs(e.difference-std::log2(settings[e.a].scale/settings[e.b].scale)));
    }
    stats.pairs=int(links.size());
    stats.before=percentile(before,.5);
    stats.after=percentile(after,.5);
    stats.p90=percentile(after,.9);

    // Where a second frame has intact highlights, route seams away from
    // clipped areas. Never discard the only observation of a scene point.
    cv::Mat safe=cv::Mat::zeros(bounds.size(),CV_8U);
    std::vector<cv::Mat> clipped(count);
    for(int i=0;i<count;++i) {
        clipped[i].create(pixels[i].size(),CV_8U);
        for(int y=0;y<pixels[i].rows;++y) {
            auto* dst=clipped[i].ptr<uchar>(y);
            auto* p=pixels[i].ptr<cv::Vec3w>(y);
            for(int x=0;x<pixels[i].cols;++x) dst[x]=peak(p[x])>=62600 ? 255:0;
        }
        cv::Mat good=valid[i] & ~clipped[i];
        cv::erode(good,good,cv::Mat(),{-1,-1},3,cv::BORDER_CONSTANT,0);
        auto region=safe(boxes[i]-bounds.tl());
        cv::bitwise_or(region,good,region);
    }
    for(int i=0;i<count;++i) {
        if(cancel) throw EngineError("Abgebrochen");
        cv::Mat remove=clipped[i] & safe(boxes[i]-bounds.tl()) & valid[i];
        stats.clippedAvoided+=cv::countNonZero(remove);
        valid[i].release();
        masks[i].setTo(0,remove);
        cv::Mat normalized=pixels[i].clone();
        pixels[i].release();
        applyRawBalance(normalized,settings[i],false);
        normalized.convertTo(images[i],CV_8UC3,1./257.);
    }
    return stats;
}
} // namespace panorama
