cmake_minimum_required(VERSION 3.18)
project(arkhos VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ARKHOS_ENABLE_OPENMP "Enable OpenMP parallelism" ON)
option(ARKHOS_ENABLE_NATIVE_SIMD "Enable -march=native SIMD flags" OFF)
option(ARKHOS_ENABLE_CUDA "Enable optional CUDA backend (Phase 6)" OFF)
option(ARKHOS_BUILD_TESTS "Build C++ unit tests" ON)

add_library(arkhos_core STATIC
    engine/src/mmap_file.cpp
    engine/src/format.cpp
)

target_include_directories(arkhos_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/engine/include
)

target_compile_definitions(arkhos_core PUBLIC
    ARKHOS_VERSION="${PROJECT_VERSION}"
)

if(MSVC)
    target_compile_options(arkhos_core PRIVATE /W4)
else()
    target_compile_options(arkhos_core PRIVATE -Wall -Wextra -Wpedantic)
    if(ARKHOS_ENABLE_NATIVE_SIMD)
        target_compile_options(arkhos_core PRIVATE -march=native)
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
endif()
