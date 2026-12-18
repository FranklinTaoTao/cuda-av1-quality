cmake_minimum_required(VERSION 3.24)
project(CudaAv1Quality LANGUAGES C CXX)

# Build the video encoder with its own regression suite. The upstream
# AVIF-only test corpus is outside this source distribution.
set(AV1GPU_CUDA ON)
set(AV1GPU_TESTS OFF)
add_subdirectory(third_party/av1gpu EXCLUDE_FROM_ALL)
add_custom_target(video ALL DEPENDS av1gpu-video)

# Put the converter alongside the CLI for single-config generators.
# Reconfigure when either script changes.
configure_file(tools/encode.py third_party/av1gpu/encode.py COPYONLY)
if(WIN32)
    configure_file(tools/encode.cmd third_party/av1gpu/encode.cmd COPYONLY)
endif()
