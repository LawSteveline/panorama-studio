#pragma once

#include "core/project_types.hpp"

namespace panorama {

class PanoramaEngine {
public:
    RenderResult run(const PanoramaProject& project, const ProgressCallback& progress, std::atomic_bool& cancelRequested);
};

} // namespace panorama
