cmake_minimum_required(VERSION 3.24)


# GPU builds default to the ROCm compiler. Set CXX or -DCMAKE_CXX_COMPILER to override.
if (USE_GPU AND NOT DEFINED ENV{CXX} AND NOT CMAKE_CXX_COMPILER)
    set(CMAKE_CXX_COMPILER amdclang++)
endif()
project(ABCG CXX)

# Text color settings taken from here
# https://stackoverflow.com/questions/18968979/how-to-make-colorized-message-with-cmake
string(ASCII 27 Esc)
set(ColorReset "${Esc}[m")
set(BoldRed    "${Esc}[1;31m")
set(BoldYellow "${Esc}[1;33m")
set(BoldBlue   "${Esc}[1;34m")

# Set the C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# Default CMake build type if not specified (release includes -O3)
if(NOT CMAKE_BUILD_TYPE)
        message(STATUS "No ${BoldBlue}CMAKE_BUILD_TYPE${ColorReset} specified, setting build type to ${BoldYellow}RELEASE${ColorReset}.")
        set(CMAKE_BUILD_TYPE RELEASE CACHE STRING "Build type for project." FORCE)
endif()

# Find necessary packages
find_package(MPI REQUIRED)

option(USE_LOCALITY "Use MPI Advance Locality-Aware" OFF)
if (USE_LOCALITY)
    find_package(locality_aware REQUIRED)
    message(STATUS "Building ${BoldBlue}with${ColorReset} MPI Advance")
else()
    message(STATUS "Building ${BoldRed}without${ColorReset} MPI Advance")
endif()

add_library(abcg src/cg.cpp)
target_include_directories(abcg PUBLIC src)
target_link_libraries(abcg PUBLIC MPI::MPI_CXX)

if (USE_LOCALITY)
    target_compile_definitions(abcg PUBLIC MPIL)
    target_link_libraries(abcg PUBLIC MPIAdvance::locality_aware)
endif()


option(USE_GPU "Build the GPU (HIP) version of CG" OFF)
if (USE_GPU)
    # Defaults for Tuolumne (MI300A). Pass -DCMAKE_HIP_ARCHITECTURES=... to override.
    if (NOT DEFINED CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES gfx942)
    endif()
    # Let find_package locate rocBLAS/rocSPARSE from the loaded ROCm module.
    if (DEFINED ENV{ROCM_PATH})
        list(APPEND CMAKE_PREFIX_PATH $ENV{ROCM_PATH})
    endif()

    enable_language(HIP)
    find_package(rocblas REQUIRED)
    find_package(rocsparse REQUIRED)

    add_library(abcgd src/gpu/cgd.cpp)
    set_source_files_properties(src/gpu/cgd.cpp PROPERTIES LANGUAGE HIP)
    target_include_directories(abcgd PUBLIC src)
    # FindMPI only passes MPI's include dirs to C/C++ compiles, not HIP.
    target_include_directories(abcgd PUBLIC ${MPI_CXX_INCLUDE_DIRS})
    target_link_libraries(abcgd PUBLIC MPI::MPI_CXX roc::rocblas roc::rocsparse)
    # Cray MPICH needs the GTL library linked for GPU-aware MPI (MPICH_GPU_SUPPORT_ENABLED=1)
    find_library(MPI_GTL_HSA mpi_gtl_hsa HINTS $ENV{CRAY_MPICH_ROOTDIR}/gtl/lib /opt/cray/pe/mpich/9.0.1/gtl/lib)
    if (MPI_GTL_HSA)
        target_link_libraries(abcgd PUBLIC ${MPI_GTL_HSA})
    else()
        message(WARNING "mpi_gtl_hsa not found, GPU-aware MPI will not work")
    endif()

    # MPI Advance is optional, as on the CPU side
    if (USE_LOCALITY)
        # Stop early if locality_aware has no GPU neighbor algorithms (wrong branch or old header)
        include(CheckCXXSourceCompiles)
        get_target_property(LA_INCLUDES MPIAdvance::locality_aware INTERFACE_INCLUDE_DIRECTORIES)
        set(CMAKE_REQUIRED_INCLUDES ${MPI_CXX_INCLUDE_DIRS} ${LA_INCLUDES})
        set(CMAKE_REQUIRED_DEFINITIONS -DGPU -DGPU_AWARE)
        check_cxx_source_compiles("
            #include <mpi.h>
            #include <locality_aware.h>
            int main() { return NEIGHBOR_ALLTOALLV_GPU_STANDARD + NEIGHBOR_ALLTOALLV_INIT_GPU_STANDARD; }
        " LOCALITY_HAS_GPU_ALGORITHMS)
        unset(CMAKE_REQUIRED_INCLUDES)
        unset(CMAKE_REQUIRED_DEFINITIONS)
        if (NOT LOCALITY_HAS_GPU_ALGORITHMS)
            message(FATAL_ERROR "locality_aware has no GPU neighbor algorithms. Use the develop branch, built with GPU and GPU_AWARE.")
        endif()

        target_compile_definitions(abcgd PUBLIC GPU GPU_AWARE)
        target_link_libraries(abcgd PUBLIC MPIAdvance::locality_aware)
    endif()
endif()
add_subdirectory(benchmarks)

