#pragma once

#include "core/project_types.hpp"

namespace panorama {

class ProjectStore {
public:
    static void save(const PanoramaProject& project, const fs::path& path);
    static PanoramaProject load(const fs::path& path);
};

} // namespace panorama
