# Locate the patched llama.cpp/ggml tree and its prebuilt libraries.
#
# Two modes:
#   1) prebuilt: DIFFSINGER_GGML_LIB_DIR points at a llama.cpp build tree (default: the
#      gsv.cpp reference build). Libraries are globbed for, Release preferred.
#   2) source:  DIFFSINGER_GGML_LIB_DIR empty -> add llama.cpp as a subproject (slower).
#
# The ggml tree must contain the gsv.cpp audio patch (conv1d / conv_direct_1d / GRU ...).

# llama.cpp + ggml source tree patched for this project (Vulkan/audio ops).
# Configure with -DDIFFSINGER_LLAMA_DIR=... or export DS_LLAMA_DIR before configuring.
if(DEFINED ENV{DS_LLAMA_DIR})
    set(DIFFSINGER_LLAMA_DIR "$ENV{DS_LLAMA_DIR}" CACHE PATH "llama.cpp source tree (patched)")
else()
    set(DIFFSINGER_LLAMA_DIR "${CMAKE_SOURCE_DIR}/third_party/llama.cpp" CACHE PATH "llama.cpp source tree (patched)")
endif()
set(DIFFSINGER_GGML_LIB_DIR "${DIFFSINGER_LLAMA_DIR}/build-vk-rel" CACHE PATH "llama.cpp build tree with ggml libs (empty = build as subproject)")

if(NOT EXISTS "${DIFFSINGER_LLAMA_DIR}/ggml/include/ggml.h")
    message(FATAL_ERROR "llama.cpp not found at '${DIFFSINGER_LLAMA_DIR}' (set -DDIFFSINGER_LLAMA_DIR=...)")
endif()

set(DIFFSINGER_GGML_INCLUDES
    "${DIFFSINGER_LLAMA_DIR}/ggml/include"
    "${DIFFSINGER_LLAMA_DIR}/ggml/src")

set(DIFFSINGER_GGML_LIBS "")
if(DIFFSINGER_GGML_LIB_DIR)
    file(GLOB_RECURSE _ggml_candidates
        "${DIFFSINGER_GGML_LIB_DIR}/*.lib"
        "${DIFFSINGER_GGML_LIB_DIR}/*.a"
        "${DIFFSINGER_GGML_LIB_DIR}/*.so")
    foreach(_name ggml-base ggml-cpu ggml-vulkan ggml)
        set(_picked "")
        foreach(_cand ${_ggml_candidates})
            get_filename_component(_stem "${_cand}" NAME_WE)
            string(REGEX REPLACE "^lib" "" _stem "${_stem}")
            if(_stem STREQUAL _name)
                # prefer a Release/ path when both Debug and Release exist
                if(_cand MATCHES "/Release/" OR _picked STREQUAL "")
                    set(_picked "${_cand}")
                endif()
                if(_cand MATCHES "/Release/")
                    break()
                endif()
            endif()
        endforeach()
        if(_picked STREQUAL "")
            message(FATAL_ERROR "ggml library '${_name}' not found under '${DIFFSINGER_GGML_LIB_DIR}'")
        endif()
        list(APPEND DIFFSINGER_GGML_LIBS "${_picked}")
        message(STATUS "ggml: ${_name} -> ${_picked}")
    endforeach()
else()
    set(GGML_VULKAN ON CACHE BOOL "" FORCE)
    set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    add_subdirectory("${DIFFSINGER_LLAMA_DIR}" "${CMAKE_BINARY_DIR}/llama.cpp" EXCLUDE_FROM_ALL)
    set(DIFFSINGER_GGML_LIBS ggml ggml-base ggml-cpu ggml-vulkan)
endif()
