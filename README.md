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

The GPU version (the `abcgd` library and `benchmark_cgd`, in `src/gpu` and `benchmarks`) is optional
and off by default. It needs ROCm (rocBLAS and rocSPARSE) and a GPU-aware MPI. Load a ROCm module
first so that `amdclang++` is on your path.

```bash
mkdir build_gpu && cd build_gpu
# Plain MPI GPU build
cmake -DUSE_GPU=ON ..
# GPU build that also includes the MPI Advance variants
cmake -DUSE_GPU=ON -DUSE_LOCALITY=ON -DCMAKE_PREFIX_PATH=<path to MPI Advance install> ..
make
```

The MPI Advance install must be `locality_aware` from the `develop` branch, built with HIP
(`-DUSE_HIP=ON`). Without `-DUSE_LOCALITY=ON`, `benchmark_cgd` runs only the plain MPI version.

The compiler defaults to `amdclang++`, the GPU architecture to `gfx942` (MI300A), and ROCm is found
through `ROCM_PATH`. Each can be overridden with `CXX=...`, `-DCMAKE_HIP_ARCHITECTURES=...`, or by
adding the ROCm install to `-DCMAKE_PREFIX_PATH`. Configure with the plain compiler, not the
`mpicxx` wrapper: CMake's MPI module then passes MPI's include path to the HIP compile.

The GPU benchmark takes the same arguments as the CPU one. Run it with one GPU per MPI rank:

```bash
# CPU, from the CPU build directory
<mpi running command> ./benchmarks/benchmark_cg_mpi ../test_data/Dubcova2.pm
# GPU, from the GPU build directory
MPICH_GPU_SUPPORT_ENABLED=1 HSA_XNACK=1 <mpi running command> ./benchmarks/benchmark_cgd ../test_data/Dubcova2.pm
```

`MPICH_GPU_SUPPORT_ENABLED=1` and `HSA_XNACK=1` let Cray MPICH send directly from GPU memory. On
Tuolumne the run command for 4 GPUs on one node is `flux run -N1 -n4 -g1`. Matrices are PETSc binary
`.pm` files. Other matrices, for example from SuiteSparse, have to be converted from Matrix Market
(`.mtx`) to that format first.
