cmake_minimum_required(VERSION 3.18)
project(arkhos VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ARKHOS_ENABLE_OPENMP "Enable OpenMP parallelism" ON)
option(ARKHOS_ENABLE_AVX2 "Enable AVX2 + FMA SIMD instructions on x86_64" ON)
option(ARKHOS_ENABLE_NATIVE_SIMD "Enable -march=native SIMD flags" OFF)
option(ARKHOS_ENABLE_CUDA "Enable optional CUDA backend (Phase 6)" OFF)
option(ARKHOS_BUILD_TESTS "Build C++ unit tests" ON)

include(FetchContent)

set(JSON_BuildTests OFF CACHE INTERNAL "")
set(JSON_Install OFF CACHE INTERNAL "")
FetchContent_Declare(
    nlohmann_json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)

set(HTTPLIB_COMPILE OFF CACHE INTERNAL "")
set(HTTPLIB_INSTALL OFF CACHE INTERNAL "")
set(HTTPLIB_USE_OPENSSL_IF_AVAILABLE OFF CACHE INTERNAL "")
set(HTTPLIB_USE_ZLIB_IF_AVAILABLE OFF CACHE INTERNAL "")
set(HTTPLIB_USE_BROTLI_IF_AVAILABLE OFF CACHE INTERNAL "")
FetchContent_Declare(
    httplib
    URL https://github.com/yhirose/cpp-httplib/archive/refs/tags/v0.18.3.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)

FetchContent_MakeAvailable(nlohmann_json httplib)

add_library(arkhos_core STATIC
    engine/src/mmap_file.cpp
    engine/src/format.cpp
    engine/src/tokenizer.cpp
    engine/src/backend/cpu_scalar.cpp
    engine/src/backend/cpu_simd.cpp
    engine/src/block_manager.cpp
    engine/src/sampler.cpp
    engine/src/model.cpp
    engine/src/scheduler.cpp
    engine/src/engine.cpp
    engine/src/server.cpp
)

target_link_libraries(arkhos_core PUBLIC
    nlohmann_json::nlohmann_json
    httplib::httplib
)

if(WIN32)
    target_compile_definitions(arkhos_core PUBLIC _WIN32_WINNT=0x0A00)
    target_link_libraries(arkhos_core PUBLIC ws2_32)
endif()

target_include_directories(arkhos_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/engine/include
)

target_compile_definitions(arkhos_core PUBLIC
    ARKHOS_VERSION="${PROJECT_VERSION}"
)

if(MSVC)
    target_compile_options(arkhos_core PRIVATE /W4)
    if(ARKHOS_ENABLE_AVX2)
        target_compile_options(arkhos_core PRIVATE /arch:AVX2)
    endif()
else()
    target_compile_options(arkhos_core PRIVATE -Wall -Wextra -Wpedantic)
    if(ARKHOS_ENABLE_NATIVE_SIMD)
        target_compile_options(arkhos_core PRIVATE -march=native)
    elseif(ARKHOS_ENABLE_AVX2 AND (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|i686"))
        target_compile_options(arkhos_core PRIVATE -mavx2 -mfma)
    endif()
endif()

if(ARKHOS_ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(arkhos_core PUBLIC OpenMP::OpenMP_CXX)
        target_compile_definitions(arkhos_core PUBLIC ARKHOS_HAS_OPENMP=1)
    endif()
endif()

add_executable(arkhos
    engine/src/main.cpp
)
target_link_libraries(arkhos PRIVATE arkhos_core)

if(ARKHOS_BUILD_TESTS)
    enable_testing()

    add_executable(test_mmap
        engine/tests/test_mmap.cpp
    )
    target_link_libraries(test_mmap PRIVATE arkhos_core)
    add_test(NAME test_mmap COMMAND test_mmap)

    add_executable(test_format
        engine/tests/test_format.cpp
    )
    target_link_libraries(test_format PRIVATE arkhos_core)
    add_test(NAME test_format COMMAND test_format)

    add_executable(test_ops_scalar
        engine/tests/test_ops_scalar.cpp
    )
    target_link_libraries(test_ops_scalar PRIVATE arkhos_core)
    add_test(NAME test_ops_scalar COMMAND test_ops_scalar)

    add_executable(test_sampler
        engine/tests/test_sampler.cpp
    )
    target_link_libraries(test_sampler PRIVATE arkhos_core)
    add_test(NAME test_sampler COMMAND test_sampler)

    add_executable(test_tokenizer
        engine/tests/test_tokenizer.cpp
    )
    target_link_libraries(test_tokenizer PRIVATE arkhos_core)
    add_test(NAME test_tokenizer COMMAND test_tokenizer)

    add_executable(test_block_manager
        engine/tests/test_block_manager.cpp
    )
    target_link_libraries(test_block_manager PRIVATE arkhos_core)
    add_test(NAME test_block_manager COMMAND test_block_manager)

    add_executable(test_paged_attention
        engine/tests/test_paged_attention.cpp
    )
    target_link_libraries(test_paged_attention PRIVATE arkhos_core)
    add_test(NAME test_paged_attention COMMAND test_paged_attention)

    add_executable(test_ops_simd
        engine/tests/test_ops_simd.cpp
    )
    target_link_libraries(test_ops_simd PRIVATE arkhos_core)
    add_test(NAME test_ops_simd COMMAND test_ops_simd)

    add_executable(test_scheduler
        engine/tests/test_scheduler.cpp
    )
    target_link_libraries(test_scheduler PRIVATE arkhos_core)
    add_test(NAME test_scheduler COMMAND test_scheduler)

    add_executable(test_server_parsing
        engine/tests/test_server_parsing.cpp
    )
    target_link_libraries(test_server_parsing PRIVATE arkhos_core)
    add_test(NAME test_server_parsing COMMAND test_server_parsing)
endif()
