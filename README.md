# ABCG
<i>A</i>manda <i>B</i>ienz's _CG_ solver. 

Currently offers two variants:
1. Baseline MPI version
2. MPI Advance version

By default, the code will only build the MPI version. To enable the MPI Advance version, make sure that CMake can find your installation of MPI Advance and set the `USE_LOCALITY` flag. Both modes are fairly simple CMake builds:
```bash
mkdir build && cd build
# MPI Only build
cmake ..
# MPI + MPI Advance build
cmake -DUSE_LOCALITY=ON -DCMAKE_PREFIX_PATH=<path to MPI Advance> ..
make
```

To run, point the executable to the path of the `.pm` matrix file to use. An optional second parameter that controls the number of tests to do can be added after the matrix path like so:
```bash
# Assuming you are in the build directory:
<mpi running command> ./benchmarks/benchmark_cg_mpi ../test_data/Dubcova2.pm
# To run the MPI advance version
<mpi running command> ./benchmarks/benchmark_cg_mpil ../test_data/Dubcova2.pm
```

The clang-formatting for this project uses a column width of 100 characters per file to help some of the longer C++ tuples remain in a readable fashion.

## GPU build (HIP)

The GPU version (the `abcgd` library, in `src/gpu`) is optional and off by default. It needs
ROCm with rocBLAS and rocSPARSE, a GPU-aware MPI, and MPI Advance `locality_aware` built with HIP
(`-DUSE_HIP=ON`, `develop` branch) and installed. Example on Tuolumne:

    module load rocmcc/6.4.0-magic
    CXX=amdclang++ cmake -S . -B build_gpu -DUSE_LOCALITY=ON -DUSE_GPU=ON \
        -DCMAKE_HIP_ARCHITECTURES=gfx942 \
        -DCMAKE_PREFIX_PATH="<path to MPI Advance install>;/opt/rocm-6.4.0"
    cmake --build build_gpu --target abcgd

Configure with the plain compiler (`CXX=amdclang++`), not the `mpicxx` wrapper. CMake's MPI module
then finds MPI itself and passes its include path to the HIP compile. With the wrapper as the
compiler that path is empty and `mpi.h` is not found. `gfx942` is the MI300A architecture; change
it for other GPUs.
