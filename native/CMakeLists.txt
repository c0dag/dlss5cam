cmake_minimum_required(VERSION 3.24)
project(veyra_cam_nr LANGUAGES C CXX)

# Slim fork of Veyra (github.com/Likely7/Veyra-NRVideo, GPL-3.0): only the
# NGX core host and the DLSS NR adapter, wrapped in a C API for a webcam app.

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# nvsdk_ngx_s.lib is built against the static CRT, same as upstream Veyra.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

set(DLSS_SDK_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/dlss-sdk" CACHE PATH "NVIDIA DLSS SDK root")
if(NOT EXISTS "${DLSS_SDK_ROOT}/include/nvsdk_ngx.h")
  message(FATAL_ERROR "DLSS_SDK_ROOT must point at the NVIDIA DLSS SDK (include/nvsdk_ngx.h missing)")
endif()

add_library(veyra_cam_nr SHARED
  src/VeyraCamNr.cpp
  src/Support.cpp
  src/ngx/DlssNrRuntimeAdapter.cpp
  src/ngx/NgxCoreHost.cpp
  src/ngx/NvapiLifetime.cpp)
target_include_directories(veyra_cam_nr PRIVATE include "${DLSS_SDK_ROOT}/include")
target_compile_definitions(veyra_cam_nr PRIVATE
  UNICODE _UNICODE WIN32_LEAN_AND_MEAN NOMINMAX VEYRA_EXPERIMENTAL_LOCAL_DLSSNR=1)
target_compile_options(veyra_cam_nr PRIVATE /utf-8 /permissive- /EHsc /W3)
target_link_libraries(veyra_cam_nr PRIVATE d3d12 dxgi
  "${DLSS_SDK_ROOT}/lib/Windows_x86_64/x64/$<IF:$<CONFIG:Debug>,nvsdk_ngx_s_dbg.lib,nvsdk_ngx_s.lib>")
