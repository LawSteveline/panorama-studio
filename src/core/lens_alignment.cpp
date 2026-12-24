#include "core/lens_alignment.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/stitching/detail/motion_estimators.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace panorama {
namespace {
using Rotation = cv::Matx33d;
using Ray = cv::Vec3d;
struct Control { cv::Point2f a, b; };
struct Edge {
    int a, b;
    Rotation relative;
    std::vector<Control> points;
};
struct Lens {
    double focal, radial, edge;
    Ray ray(cv::Point2f p) const {
        return cv::normalize(Ray(p.x, p.y, focal * (1 + radial * p.dot(p) / (edge * edge))));
    }
};

// Orthogonal Procrustes fit from camera B into camera A.
Rotation fitRotation(const std::vector<Control>& points, Lens lens) {
    Rotation covariance = Rotation::zeros();
    for (auto p : points) covariance += lens.ray(p.a) * lens.ray(p.b).t();
    cv::SVD svd{cv::Mat(covariance)};
    cv::Mat result = svd.u * svd.vt;
    if (cv::determinant(result) < 0) {
        svd.u.col(2) *= -1;
        result = svd.u * svd.vt;
    }
    return Rotation(result);
}

struct Features {
    std::vector<cv::KeyPoint> keys;
    cv::Mat descriptors;
};

std::vector<Edge> matchPairs(const std::vector<cv::Mat>& frames, Lens lens,
                             const ProgressCallback& progress, std::atomic_bool& cancel) {
    const int n = static_cast<int>(frames.size());
    const cv::Point2f center((frames[0].cols-1)*0.5f, (frames[0].rows-1)*0.5f);
    std::vector<Features> features(n);
    auto sift = cv::SIFT::create(4200, 3, 0.016);
    auto contrast = cv::createCLAHE(2.5);
    for (int i=0; i<n; ++i) {
        if (cancel) throw EngineError("Abgebrochen");
        if (progress) progress({"Kontrollpunkte", "Strukturen im Telebild", i+1, n});
        cv::Mat gray;
        cv::cvtColor(frames[i], gray, cv::COLOR_BGR2GRAY);
        contrast->apply(gray, gray);
        auto& f = features[i];
        sift->detectAndCompute(gray, cv::noArray(), f.keys, f.descriptors);
        // RootSIFT
        for (int j=0; j<f.descriptors.rows; ++j)
            cv::normalize(f.descriptors.row(j), f.descriptors.row(j), 1, 0, cv::NORM_L1);
        if (!f.descriptors.empty()) cv::sqrt(f.descriptors, f.descriptors);
    }
    std::vector<std::vector<Edge>> pairs(n);
    cv::parallel_for_(cv::Range(0,n), [&](const cv::Range& range) {
        for (int a=range.start; a<range.end && !cancel; ++a) {
            if (features[a].descriptors.rows < 12) continue;
            cv::FlannBasedMatcher matcher(cv::makePtr<cv::flann::KDTreeIndexParams>(3),
                                          cv::makePtr<cv::flann::SearchParams>(48));
            matcher.add(std::vector<cv::Mat>{features[a].descriptors});
            matcher.train();
            for (int b=a+1; b<n && !cancel; ++b) {
                if (features[b].descriptors.rows < 12) continue;
                std::vector<std::vector<cv::DMatch>> matches;
                matcher.knnMatch(features[b].descriptors, matches, 2);
                std::vector<cv::Point2f> x,y;
                std::vector<bool> used(features[a].keys.size());
                for (auto& m : matches) {
                    if (m.size()!=2 || m[0].distance >= .72*m[1].distance || used[m[0].trainIdx]) continue;
                    used[m[0].trainIdx] = true;
                    x.push_back(features[a].keys[m[0].trainIdx].pt-center);
                    y.push_back(features[b].keys[m[0].queryIdx].pt-center);
                }
                if (x.size()<14) continue;
                cv::Mat mask;
                if (cv::findHomography(x,y,cv::RANSAC,3,mask,1000,.995).empty()) continue;
                Edge e{a,b,{},{}};
                for (size_t j=0; j<x.size(); ++j)
                    if (mask.at<uchar>(int(j))) e.points.push_back({x[j],y[j]});
                if (e.points.size()<12 || e.points.size()<x.size()*.22) continue;
                for (double tolerance : {10., 5.}) {
                    e.relative = fitRotation(e.points,lens);
                    std::erase_if(e.points,[&](Control c) {
                        return cv::norm(lens.ray(c.a)-e.relative*lens.ray(c.b))*lens.focal > tolerance;
                    });
                    if (e.points.size()<12) break;
                }
                if (e.points.size()<12) continue;
                std::vector<cv::Point2f> spread;
                for (auto c:e.points) spread.push_back(c.a);
                auto box = cv::boundingRect(spread);
                if (std::max(box.width,box.height)<.10*lens.edge) continue;
                e.relative = fitRotation(e.points,lens);
                pairs[a].push_back(std::move(e));
            }
        }
    });
    if (cancel) throw EngineError("Abgebrochen");
    std::vector<Edge> edges;
    for (auto& row:pairs) for(auto& e:row) edges.push_back(std::move(e));
    std::stable_sort(edges.begin(),edges.end(),[](auto& a,auto& b){return a.points.size()>b.points.size();});
    return edges;
}

// Robust bundle adjustment on the unit sphere. Each observation touches two
// rotations and the same two lens parameters. Fix the root to remove gauge freedom.
void refine(std::vector<Rotation>& r, const std::vector<Edge>& edges, Lens& lens, int root) {
    const int shared = int(3*r.size());
    const double initial = lens.focal;
    for (int iteration=0;iteration<18;++iteration) {
        cv::Mat1d h = cv::Mat1d::eye(shared+2,shared+2)*1e-8;
        cv::Mat1d rhs(shared+2,1,0.);
        Lens zoom=lens, bend=lens;
        zoom.focal *= 1.000001;
        bend.radial += 1e-6;
        const double scale = std::max(.7, 8.*std::pow(.68,iteration));
        for (const auto& e:edges) {
            int idx[8]={3*e.a,3*e.a+1,3*e.a+2,3*e.b,3*e.b+1,3*e.b+2,shared,shared+1};
            for (auto p:e.points) {
                const Ray u=r[e.a]*lens.ray(p.a), v=r[e.b]*lens.ray(p.b), error=u-v;
                double weight=1./(1.+error.dot(error)*lens.focal*lens.focal/(scale*scale));
                Ray jac[8];
                for(int k=0;k<3;++k) {
                    Ray axis{}; axis[k]=1;
                    jac[k]=axis.cross(u);
                    jac[k+3]=v.cross(axis);
                }
                auto derivative = [&](Lens test) {
                    return (r[e.a]*test.ray(p.a)-r[e.b]*test.ray(p.b)-error)*1e6;
                };
                jac[6]=derivative(zoom)+error;
                jac[7]=derivative(bend);
                for(int i=0;i<8;++i) {
                    rhs(idx[i])-=weight*jac[i].dot(error);
                    for(int j=0;j<8;++j) h(idx[i],idx[j])+=weight*jac[i].dot(jac[j]);
                }
            }
        }
        for(int k=0;k<3;++k) h(3*root+k,3*root+k)+=1e6;
        // Weak regularisation keeps narrowly overlapping sequences well-conditioned.
        h(shared,shared)+=.005;
        rhs(shared)-=.005*std::log(lens.focal/initial);
        h(shared+1,shared+1)+=.005;
        rhs(shared+1)-=.005*lens.radial;
        cv::Mat1d step;
        if(!cv::solve(h,rhs,step,cv::DECOMP_CHOLESKY)) break;
        for(int i=0;i<int(r.size());++i) {
            Rotation delta;
            cv::Rodrigues(Ray(step(i*3),step(i*3+1),step(i*3+2)),delta);
            r[i]=delta*r[i];
        }
        lens.focal=std::clamp(lens.focal*std::exp(step(shared)),initial*.75,initial*1.9);
        lens.radial=std::clamp(lens.radial+step(shared+1),-.18,.18);
        if (iteration>8 && cv::norm(step)<1e-8) break;
    }
}
// A smooth residual field in ideal camera coordinates compensates for small
// deviations from a pure tripod rotation. Grid values are in preview pixels.
struct Sample {
    std::array<int,4> nodes;
    std::array<double,4> w;
    Sample(cv::Point2d p, cv::Size size, cv::Size grid) {
        double x = std::clamp((p.x / size.width + .5) * (grid.width-1), 0., grid.width-1.00001);
        double y = std::clamp((p.y / size.height + .5) * (grid.height-1), 0., grid.height-1.00001);
        int start = int(y)*grid.width + int(x);
        nodes = {start,start+1,start+grid.width,start+grid.width+1};
        x -= int(x);
        y -= int(y);
        w = {(1-x)*(1-y),x*(1-y),(1-x)*y,x*y};
    }
    cv::Vec2d read(const cv::Mat& field) const {
        cv::Vec2d value{};
        for(int i=0;i<4;++i) value+=field.ptr<cv::Vec2d>()[nodes[i]]*w[i];
        return value;
    }
    void add(cv::Mat& field, cv::Vec2d error, double weight) const {
        for(int i=0;i<4;++i)
            field.ptr<Ray>()[nodes[i]]+=Ray(error[0],error[1],1.)*(weight*w[i]);
    }
};

struct Constraint {
    int a,b;
    Sample sa,sb;
    cv::Vec2d delta;
    cv::Matx22d toA;
    bool test;
};

void localFit(LensAlignment& out, const std::vector<Edge>& edges, const std::vector<Rotation>& r,
              Lens lens, cv::Size size) {
    const cv::Size grid(std::max(5,size.width/90+1),std::max(5,size.height/90+1));
    std::vector<cv::Mat> fields(r.size());
    for(auto& f:fields) f=cv::Mat::zeros(grid,CV_64FC2);
    std::vector<Constraint> constraints;
    auto project=[&](Ray ray){return cv::Point2d(ray[0],ray[1])*(lens.focal/ray[2]);};
    for(const auto& e:edges) {
        Rotation rel=r[e.a].t()*r[e.b];
        cv::Matx22d toA(rel(0,0),rel(0,1),rel(1,0),rel(1,1));
        for(auto c:e.points) {
            auto a=project(lens.ray(c.a)), b=project(lens.ray(c.b));
            auto delta=a-project(rel*lens.ray(c.b));
            if(cv::norm(delta)>6) continue;
            constraints.push_back({e.a,e.b,{a,size,grid},{b,size,grid},cv::Vec2d(delta.x,delta.y),
                                   toA,constraints.size()%10==0});
        }
    }
    std::vector<double> errors, before;
    for(int pass=0;pass<=32;++pass) {
        std::vector<cv::Mat> sums(r.size());
        for(auto& m:sums) m=cv::Mat::zeros(grid,CV_64FC3);
        for(const auto& c:constraints) {
            cv::Vec2d residual=c.delta-c.sa.read(fields[c.a])+c.toA*c.sb.read(fields[c.b]);
            if(c.test) {
                if(pass==32) {
                    errors.push_back(cv::norm(residual));
                    before.push_back(cv::norm(c.delta));
                }
                continue;
            }
            double weight=1./(1.+residual.dot(residual)*(pass<8?.25:2.));
            c.sa.add(sums[c.a],residual,weight);
            c.sb.add(sums[c.b],-c.toA.t()*residual,weight);
        }
        if(pass==32) break;
        for(size_t i=0;i<fields.size();++i) {
            cv::Mat smooth;
            cv::blur(fields[i],smooth,{3,3});
            for(int j=0;j<grid.area();++j) {
                auto& v=fields[i].ptr<cv::Vec2d>()[j];
                auto sum=sums[i].ptr<Ray>()[j];
                v+=(cv::Vec2d(sum[0],sum[1])*.48 + (smooth.ptr<cv::Vec2d>()[j]-v)*2. - v*.03)/(sum[2]+2.1);
                if(cv::norm(v)>4.) v=cv::normalize(v)*4.;
            }
        }
    }
    if(errors.empty()) return;
    std::sort(errors.begin(),errors.end());
    std::sort(before.begin(),before.end());
    out.before=before[before.size()/2];
    bool improved=errors[errors.size()/2]<out.before && errors[errors.size()*9/10]<before[before.size()*9/10];
    if(!improved) errors=before;
    out.medianError=errors[errors.size()/2];
    out.p90Error=errors[errors.size()*9/10];
    for(int i:out.indices) {
        cv::Mat field;
        if(improved) fields[i].convertTo(field,CV_32FC2);
        out.offsets.push_back(field);
    }
}
} // namespace

LensAlignment alignLens(const std::vector<cv::Mat>& frames, double initialFocal,
                        const ProgressCallback& progress, std::atomic_bool& cancel) {
    int n=int(frames.size());
    if(n<2) return {};
    Lens lens{initialFocal,0.,double(std::max(frames[0].cols,frames[0].rows))};
    auto edges=matchPairs(frames,lens,progress,cancel);
    if(edges.empty()) return {};
    std::vector<Rotation> r(n,Rotation::eye());
    // Start in the largest connected component, then follow strongest links.
    std::vector<int> component(n);
    std::iota(component.begin(),component.end(),0);
    for(auto& e:edges) {
        int from=component[e.b],to=component[e.a];
        std::replace(component.begin(),component.end(),from,to);
    }
    int root=0;
    for(int i=1;i<n;++i)
        if(std::count(component.begin(),component.end(),component[i]) >
           std::count(component.begin(),component.end(),component[root])) root=i;
    std::erase_if(edges,[&](auto& e){return component[e.a]!=component[root];});
    std::vector<bool> seen(n);
    seen[root]=true;
    while(true) {
        auto it=std::find_if(edges.begin(),edges.end(),[&](auto& e){return seen[e.a]!=seen[e.b];});
        if(it==edges.end()) break;
        if(seen[it->a]) r[it->b]=r[it->a]*it->relative;
        else r[it->a]=r[it->b]*it->relative.t();
        seen[it->a]=seen[it->b]=true;
    }
    refine(r,edges,lens,root);
    LensAlignment out;
    std::vector<double> errors;
    std::vector<int> support(n);
    for(auto& e:edges) {
        std::vector<double> local;
        for(auto c:e.points) local.push_back(lens.focal*cv::norm(r[e.a]*lens.ray(c.a)-r[e.b]*lens.ray(c.b)));
        std::sort(local.begin(),local.end());
        if(local[local.size()/2]>2.) continue;
        support[e.a]+=int(local.size());
        support[e.b]+=int(local.size());
        errors.insert(errors.end(),local.begin(),local.end());
    }
    for(int i=0;i<n;++i) if(support[i]>=16) {
        out.indices.push_back(i);
        cv::Mat rotation;
        cv::Mat(r[i]).convertTo(rotation,CV_32F);
        out.rotations.push_back(rotation);
    }
    if(out.indices.size()<2 || errors.empty()) return {};
    cv::detail::waveCorrect(out.rotations,cv::detail::WAVE_CORRECT_HORIZ);
    std::sort(errors.begin(),errors.end());
    out.focal=lens.focal;
    out.radial=lens.radial;
    out.medianError=errors[errors.size()/2];
    out.p90Error=errors[errors.size()*9/10];
    out.controls=int(errors.size());
    localFit(out,edges,r,lens,frames.front().size());
    return out;
}
} // namespace panorama
