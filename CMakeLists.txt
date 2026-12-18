cmake_minimum_required(VERSION 3.18)
project(duplex LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Pass:
#   -DLLAMA_CPP_DIR=/path/to/llama.cpp (contains include/, ggml/include/, tools/mtmd/)
#   -DLLAMA_BUILD_DIR=/path/to/libs (contains llama, mtmd, ggml, ggml-base import/shared libs)
set(LLAMA_CPP_DIR "" CACHE PATH "Path to llama.cpp source or headers directory")
set(LLAMA_BUILD_DIR "" CACHE PATH "Path to built llama.cpp directory or generated import libs")

if(NOT LLAMA_CPP_DIR)
    message(FATAL_ERROR "Set -DLLAMA_CPP_DIR=/path/to/llama.cpp")
endif()

add_library(duplex SHARED
    src/duplex.cpp
    include/duplex.h
)

target_include_directories(duplex
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${LLAMA_CPP_DIR}/include"
        "${LLAMA_CPP_DIR}/ggml/include"
        "${LLAMA_CPP_DIR}/tools/mtmd"
)

if(MSVC)
    target_compile_options(duplex PRIVATE /utf-8)
endif()

if(LLAMA_BUILD_DIR)
    find_library(LLAMA_LIB NAMES llama
        PATHS "${LLAMA_BUILD_DIR}/src" "${LLAMA_BUILD_DIR}/bin" "${LLAMA_BUILD_DIR}"
        PATH_SUFFIXES Release Debug
        REQUIRED)
    find_library(MTMD_LIB NAMES mtmd
        PATHS "${LLAMA_BUILD_DIR}/tools/mtmd" "${LLAMA_BUILD_DIR}/bin" "${LLAMA_BUILD_DIR}"
        PATH_SUFFIXES Release Debug
        REQUIRED)
    find_library(GGML_LIB NAMES ggml
        PATHS "${LLAMA_BUILD_DIR}/ggml/src" "${LLAMA_BUILD_DIR}/bin" "${LLAMA_BUILD_DIR}"
        PATH_SUFFIXES Release Debug
        REQUIRED)
    find_library(GGML_BASE_LIB NAMES ggml-base
        PATHS "${LLAMA_BUILD_DIR}/ggml/src" "${LLAMA_BUILD_DIR}/bin" "${LLAMA_BUILD_DIR}"
        PATH_SUFFIXES Release Debug)

    target_link_libraries(duplex PRIVATE "${LLAMA_LIB}" "${MTMD_LIB}" "${GGML_LIB}")
    if(GGML_BASE_LIB)
        target_link_libraries(duplex PRIVATE "${GGML_BASE_LIB}")
    endif()
else()
    target_link_libraries(duplex PRIVATE llama mtmd ggml)
endif()
