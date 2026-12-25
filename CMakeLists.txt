cmake_minimum_required(VERSION 3.25)

project(PanoramaStudio VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTORCC ON)

find_package(Qt6 6.5 REQUIRED COMPONENTS Core Gui Widgets)
find_package(OpenCV 4.8 REQUIRED COMPONENTS core imgproc imgcodecs features2d flann calib3d stitching photo)
find_package(TIFF REQUIRED)
find_package(JPEG REQUIRED)

find_path(LIBRAW_INCLUDE_DIR libraw/libraw.h REQUIRED)
find_library(LIBRAW_THREADSAFE_LIBRARY NAMES raw_r libraw_r REQUIRED)

qt_standard_project_setup()

add_executable(PanoramaStudio
    src/main.cpp
    src/core/project_types.hpp
    src/core/project_store.hpp
    src/core/project_store.cpp
    src/core/exposure_balance.cpp
    src/core/exposure_balance.hpp
    src/core/raw_decoder.hpp
    src/core/raw_decoder.cpp
    src/core/tile_blend.hpp
    src/core/tile_blend.cpp
    src/core/linear_dng.cpp
    src/core/linear_dng.hpp
    src/core/tile_exporter.hpp
    src/core/tile_exporter.cpp
    src/core/lens_alignment.cpp
    src/core/lens_alignment.hpp
    src/core/panorama_engine.hpp
    src/core/panorama_engine.cpp
    src/ui/main_window.hpp
    src/ui/main_window.cpp
    src/ui/zoomable_preview.hpp
    src/ui/zoomable_preview.cpp
)

qt_add_resources(PanoramaStudio "controls" PREFIX "/controls" BASE src/ui
    FILES src/ui/tick.xpm src/ui/plus.xpm src/ui/minus.xpm)
find_package(OpenMP COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
    target_link_libraries(PanoramaStudio PRIVATE OpenMP::OpenMP_CXX)
endif()

target_include_directories(PanoramaStudio PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${LIBRAW_INCLUDE_DIR}
)

target_link_libraries(PanoramaStudio PRIVATE
    Qt6::Core
    Qt6::Gui
    Qt6::Widgets
    ${OpenCV_LIBS}
    TIFF::TIFF
    JPEG::JPEG
    ${LIBRAW_THREADSAFE_LIBRARY}
)

target_compile_definitions(PanoramaStudio PRIVATE
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    PANORAMA_STUDIO_VERSION="${PROJECT_VERSION}"
)

if(MINGW)
    target_link_options(PanoramaStudio PRIVATE -static-libgcc -static-libstdc++)
endif()

set_target_properties(PanoramaStudio PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
)

option(PANORAMA_TESTS "Build panorama regression tests" OFF)
if(PANORAMA_TESTS)
    enable_testing()
    target_compile_definitions(PanoramaStudio PRIVATE PANORAMA_UI_TEST)
    add_test(NAME interface_smoke COMMAND PanoramaStudio --ui-test)
    set_tests_properties(interface_smoke PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen" TIMEOUT 30)
    add_executable(blend_test tests/blend_test.cpp src/core/tile_blend.cpp)
    target_include_directories(blend_test PRIVATE src)
    target_link_libraries(blend_test PRIVATE opencv_core opencv_imgproc)
    add_test(NAME tile_blending COMMAND blend_test)
    add_executable(alignment_test tests/alignment_test.cpp src/core/lens_alignment.cpp)
    target_include_directories(alignment_test PRIVATE src)
    target_link_libraries(alignment_test PRIVATE ${OpenCV_LIBS})
    add_test(NAME shared_lens_alignment COMMAND alignment_test)
    add_executable(dng_test tests/dng_test.cpp src/core/linear_dng.cpp)
    target_include_directories(dng_test PRIVATE src ${LIBRAW_INCLUDE_DIR})
    target_link_libraries(dng_test PRIVATE opencv_core opencv_imgproc TIFF::TIFF ${LIBRAW_THREADSAFE_LIBRARY})
    add_test(NAME linear_dng_roundtrip COMMAND dng_test)
    add_executable(exposure_test tests/exposure_test.cpp src/core/exposure_balance.cpp)
    target_include_directories(exposure_test PRIVATE src)
    target_link_libraries(exposure_test PRIVATE opencv_core opencv_imgproc)
    add_test(NAME exposure_balance COMMAND exposure_test)
endif()
