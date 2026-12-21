cmake_minimum_required(VERSION 3.18)
project(duplex LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(DUPLEX_BUILD_TESTS "Build duplex.cpp unit and regression tests" ON)
option(DUPLEX_ENABLE_SANITIZERS "Enable ASan/UBSan sanitizers where supported" OFF)

# Pass:
#   -DLLAMA_CPP_DIR=/path/to/llama.cpp (contains include/, ggml/include/, tools/mtmd/)
#   -DLLAMA_BUILD_DIR=/path/to/libs (contains llama, mtmd, ggml, ggml-base import/shared libs)
set(LLAMA_CPP_DIR "" CACHE PATH "Path to llama.cpp source or headers directory")
set(LLAMA_BUILD_DIR "" CACHE PATH "Path to built llama.cpp directory or generated import libs")
set(DUPLEX_TEST_MODEL "" CACHE FILEPATH "Optional GGUF model path for live CTest regression runs")
set(DUPLEX_TEST_MMPROJ "" CACHE FILEPATH "Optional mmproj GGUF path for live CTest regression runs")
set(DUPLEX_TEST_BACKEND_DIR "" CACHE PATH "Optional backend DLL/SO directory for live CTest regression runs")

if(NOT LLAMA_CPP_DIR)
    message(FATAL_ERROR "Set -DLLAMA_CPP_DIR=/path/to/llama.cpp")
endif()

function(duplex_apply_sanitizers target_name)
    if(DUPLEX_ENABLE_SANITIZERS)
        if(MSVC)
            target_compile_options(${target_name} PRIVATE /fsanitize=address)
        else()
            target_compile_options(${target_name} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
            target_link_options(${target_name} PRIVATE -fsanitize=address,undefined)
        endif()
    endif()
endfunction()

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
duplex_apply_sanitizers(duplex)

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

if(DUPLEX_BUILD_TESTS)
    include(CTest)
    enable_testing()

    # Model-free mock engine + static shim target for fast, deterministic CI testing
    add_library(duplex_mock_engine STATIC
        tests/mock_llama.cpp
        tests/mock_llama.h
    )
    target_include_directories(duplex_mock_engine
        PUBLIC
            "${CMAKE_CURRENT_SOURCE_DIR}/tests"
        PRIVATE
            "${LLAMA_CPP_DIR}/include"
            "${LLAMA_CPP_DIR}/ggml/include"
            "${LLAMA_CPP_DIR}/tools/mtmd"
    )
    if(MSVC)
        target_compile_options(duplex_mock_engine PRIVATE /utf-8)
    endif()
    duplex_apply_sanitizers(duplex_mock_engine)

    add_library(duplex_mock_shim STATIC
        src/duplex.cpp
        include/duplex.h
    )
    target_compile_definitions(duplex_mock_shim PUBLIC DUPLEX_KV_SHIM_STATIC)
    target_include_directories(duplex_mock_shim
        PUBLIC
            "${CMAKE_CURRENT_SOURCE_DIR}/include"
        PRIVATE
            "${LLAMA_CPP_DIR}/include"
            "${LLAMA_CPP_DIR}/ggml/include"
            "${LLAMA_CPP_DIR}/tools/mtmd"
    )
    target_link_libraries(duplex_mock_shim PRIVATE duplex_mock_engine)
    if(MSVC)
        target_compile_options(duplex_mock_shim PRIVATE /utf-8)
    endif()
    duplex_apply_sanitizers(duplex_mock_shim)

    add_executable(duplex_test_api_contract tests/api_contract.c)
    target_link_libraries(duplex_test_api_contract PRIVATE duplex_mock_shim duplex_mock_engine)
    if(MSVC)
        target_compile_options(duplex_test_api_contract PRIVATE /utf-8)
    endif()
    duplex_apply_sanitizers(duplex_test_api_contract)
    add_test(NAME duplex_api_contract COMMAND duplex_test_api_contract)

    add_executable(duplex_test_kv_state_fuzz tests/kv_state_fuzz.c)
    target_link_libraries(duplex_test_kv_state_fuzz PRIVATE duplex_mock_shim duplex_mock_engine)
    if(MSVC)
        target_compile_options(duplex_test_kv_state_fuzz PRIVATE /utf-8)
    endif()
    duplex_apply_sanitizers(duplex_test_kv_state_fuzz)
    add_test(NAME duplex_kv_state_fuzz COMMAND duplex_test_kv_state_fuzz)

    # Live-model regression test binaries (linked against real duplex shared library)
    add_executable(duplex_test_kv_context_safety tests/kv_context_safety.c)
    target_link_libraries(duplex_test_kv_context_safety PRIVATE duplex)
    if(MSVC)
        target_compile_options(duplex_test_kv_context_safety PRIVATE /utf-8)
    endif()
    duplex_apply_sanitizers(duplex_test_kv_context_safety)

    add_executable(duplex_test_image_rgb tests/image_rgb.c)
    target_link_libraries(duplex_test_image_rgb PRIVATE duplex)
    if(MSVC)
        target_compile_options(duplex_test_image_rgb PRIVATE /utf-8)
    endif()
    duplex_apply_sanitizers(duplex_test_image_rgb)

    if(DUPLEX_TEST_MODEL)
        add_test(
            NAME duplex_live_kv_context_safety
            COMMAND duplex_test_kv_context_safety
                "${DUPLEX_TEST_MODEL}"
                "${DUPLEX_TEST_MMPROJ}"
                "${DUPLEX_TEST_BACKEND_DIR}"
        )
    endif()
endif()
