cmake_minimum_required(VERSION 3.16)
project(drone_swarm_scheduler LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(USE_MPI "Build Program 2 (OpenMPI distributed executor)" ON)
option(USE_GBENCH "Build optional Google Benchmark harness" OFF)
option(USE_TSAN "Enable ThreadSanitizer for race-freedom check (B4)" OFF)
option(USE_ASAN "Enable AddressSanitizer" OFF)

find_package(OpenMP REQUIRED)

if(MSVC)
    add_compile_options(/W4 /O2)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
    if(NOT CMAKE_BUILD_TYPE)
        set(CMAKE_BUILD_TYPE Release)
    endif()
endif()

if(USE_TSAN AND NOT MSVC)
    add_compile_options(-fsanitize=thread -g -O1)
    add_link_options(-fsanitize=thread)
endif()

if(USE_ASAN AND NOT MSVC)
    add_compile_options(-fsanitize=address -g -O1)
    add_link_options(-fsanitize=address)
endif()

# Core scheduler library (Program 1 — NO MPI, NO networking)
add_library(swarm_core STATIC
    src/loader.cpp
    src/validator.cpp
    src/scheduler.cpp
)
target_include_directories(swarm_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(swarm_core PUBLIC OpenMP::OpenMP_CXX)

# Program 1 CLI: OpenMP Scheduler
add_executable(scheduler src/scheduler_main.cpp)
target_link_libraries(scheduler PRIVATE swarm_core)

# Standalone built-in benchmark (zero external dependencies)
add_executable(scheduler_bench benchmarks/bench_main.cpp)
target_link_libraries(scheduler_bench PRIVATE swarm_core)

# Unit tests + CTest
enable_testing()
add_executable(test_scheduler tests/test_scheduler.cpp)
target_link_libraries(test_scheduler PRIVATE swarm_core)
add_test(NAME scheduler_unit_tests COMMAND test_scheduler)

# Program 2: OpenMPI Graph-Shaped Executor (optional if MPI not installed)
if(USE_MPI)
    find_package(MPI COMPONENTS CXX QUIET)
    if(MPI_CXX_FOUND)
        add_executable(executor src/executor_mpi_main.cpp)
        target_link_libraries(executor PRIVATE swarm_core MPI::MPI_CXX)
        message(STATUS "MPI found: building Program 2 'executor'")
    else()
        message(WARNING "MPI not found: skipping Program 2 'executor'. Install OpenMPI (Ubuntu) or MS-MPI/MPICH (Windows).")
    endif()
endif()

# Optional Google Benchmark harness (Pseudocode 5)
if(USE_GBENCH)
    find_package(benchmark REQUIRED)
    add_executable(bench_google benchmarks/bench_google.cpp)
    target_link_libraries(bench_google PRIVATE swarm_core benchmark::benchmark)
endif()
