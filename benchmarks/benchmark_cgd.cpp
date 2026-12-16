#include <algorithm>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "cg.hpp"
#include "comm/allreduce_comm.hpp"
#include "gpu/cgd.hpp"
#include "gpu/comm/spmv_comm_mpi_gpu.hpp"
#include "gpu/sparse_mat_gpu.hpp"
#ifdef MPIL
#include "comm/allreduce_comm_mpil.hpp"
#include "comm/allreduce_comm_mpil_pers.hpp"
#include "gpu/comm/spmv_comm_mpil_gpu.hpp"
#include "gpu/comm/spmv_comm_mpil_pers_gpu.hpp"
#endif

// Everything needed to check a solution: b - A*x on the device and its norm
struct Problem
{
    ParMat* A;
    GPUParMat* dA;
    double *x_d, *b_d, *r_d;
    rocsparse_dnvec_descr vec_x, vec_r, vec_recv;
    SpMVCommMPIGPU* spmv_comm;
    AllreduceComm* allreduce_comm;
    double norm_b;
};

// Returns (r, r) for r = b - A*x, using the current x_d
double residual_sq(Problem& p)
{
    HIP_CHECK(
        hipMemcpyAsync(p.r_d, p.b_d, p.A->local_rows * sizeof(double), hipMemcpyDeviceToDevice, 0));
    HIP_CHECK(hipStreamSynchronize(0));
    spmv(-1.0, *p.dA, p.x_d, p.vec_x, 1.0, p.vec_r, p.vec_recv, *p.spmv_comm);
    return inner_product(p.dA->blas_handle, p.A->local_rows, p.r_d, p.r_d, *p.allreduce_comm);
}

// Solves from x = 0, reports iterations and residual, then times repeated solves
template <typename SComm, typename AComm>
void run_cgd(const char* name, Problem& p)
{
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    double t0, tfinal;
    size_t x_bytes = p.A->local_cols * sizeof(double);

    MPI_Barrier(MPI_COMM_WORLD);
    t0 = MPI_Wtime();
    HIP_CHECK(hipMemsetAsync(p.x_d, 0, x_bytes, 0));
    HIP_CHECK(hipStreamSynchronize(0));
    int conv_iter = CGd<SComm, AComm>(*p.A, *p.dA, p.x_d, p.b_d);
    tfinal        = MPI_Wtime() - t0;

    double sum = residual_sq(p);
    if (rank == 0)
    {
        printf("Sum %e\n", sum);
    }
    if (rank == 0)
    {
        printf("CG + %s: %d iter, norm %e\n", name, conv_iter, sqrt(sum) / p.norm_b);
    }

    int n_iters = 1;
    MPI_Allreduce(&tfinal, &t0, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if (t0 < 1.0)
    {
        n_iters = 1.0 / t0;
    }

    for (int test = 0; test < 5; test++)
    {
        MPI_Barrier(MPI_COMM_WORLD);
        t0 = MPI_Wtime();
        for (int i = 0; i < n_iters; i++)
        {
            HIP_CHECK(hipMemsetAsync(p.x_d, 0, x_bytes, 0));
            HIP_CHECK(hipStreamSynchronize(0));
            CGd<SComm, AComm>(*p.A, *p.dA, p.x_d, p.b_d);
        }
        tfinal = (MPI_Wtime() - t0) / n_iters;
        MPI_Allreduce(&tfinal, &t0, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        if (rank == 0)
        {
            printf("CG with %s Allreduce: %e\n", name, t0);
        }
    }
}

// Runs one SpMV/allreduce class pair over every method of each
template <typename SComm, typename AComm>
void sweep(Problem& p,
           const char* label,
           const std::vector<std::string>& spmv_names,
           const std::function<void(int)>& set_spmv,
           const std::vector<std::string>& allreduce_names,
           const std::function<void(int)>& set_allreduce)
{
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank == 0)
    {
        printf("Testing CG with %s:\n", label);
    }

    for (size_t i = 0; i < spmv_names.size(); i++)
    {
        set_spmv(i);
        for (size_t j = 0; j < allreduce_names.size(); j++)
        {
            set_allreduce(j);
            if (rank == 0)
            {
                printf("Testing with SpMV %s and Allreduce %s\n",
                       spmv_names[i].c_str(),
                       allreduce_names[j].c_str());
            }
            run_cgd<SComm, AComm>(allreduce_names[j].c_str(), p);
        }
    }
}

int main(int argc, char* argv[])
{
    MPI_Init(&argc, &argv);
#ifdef MPIL
    MPIL_Init(MPI_COMM_WORLD);
    MPIL_Comm_device_init(MPIL_COMM_WORLD);
#endif

    int rank, num_procs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    // Init matrix from file, then copy it to the GPU
    const char* filename = "Dubcova2.pm";
    if (argc > 1)
    {
        filename = argv[1];
    }
    ParMat A;
    readParMatrix(filename, A);
    form_comm(A);
    GPUParMat dA;
    copy_to_device(A, dA);

    {
        // Device vectors and halo exchange buffers
        double *x_d, *b_d, *r_d;
        HIP_CHECK(hipMalloc((void**)&x_d, A.local_cols * sizeof(double)));
        HIP_CHECK(hipMalloc((void**)&b_d, A.local_rows * sizeof(double)));
        HIP_CHECK(hipMalloc((void**)&r_d, A.local_rows * sizeof(double)));
        double* sendbuf = NULL;
        double* recvbuf = NULL;
        if (A.send_comm.size_msgs)
        {
            HIP_CHECK(hipMalloc((void**)&sendbuf, A.send_comm.size_msgs * sizeof(double)));
        }
        if (A.recv_comm.size_msgs)
        {
            HIP_CHECK(hipMalloc((void**)&recvbuf, A.recv_comm.size_msgs * sizeof(double)));
        }

        rocsparse_dnvec_descr vec_x, vec_b, vec_r, vec_recv;
        ROCSPARSE_CHECK(
            rocsparse_create_dnvec_descr(&vec_x, A.local_cols, x_d, rocsparse_datatype_f64_r));
        ROCSPARSE_CHECK(
            rocsparse_create_dnvec_descr(&vec_b, A.local_rows, b_d, rocsparse_datatype_f64_r));
        ROCSPARSE_CHECK(
            rocsparse_create_dnvec_descr(&vec_r, A.local_rows, r_d, rocsparse_datatype_f64_r));
        ROCSPARSE_CHECK(rocsparse_create_dnvec_descr(
            &vec_recv, A.recv_comm.size_msgs, recvbuf, rocsparse_datatype_f64_r));
        init_spmv_buffers(dA, vec_x, vec_b, vec_recv);

        // Plain MPI comm objects, used to form b and check residuals
        double local_sum, global_sum;
        SpMVCommMPIGPU check_spmv_comm;
        AllreduceComm check_allreduce_comm;
        check_spmv_comm.init(A, dA, sendbuf, recvbuf);
        check_allreduce_comm.init(&local_sum, &global_sum);

        // Set x to random values with a fixed seed, b = A*x
        // (x is reset to 0 before each CG)
        std::vector<double> x(A.local_cols);
        std::mt19937 rng(rank + 12345);
        std::uniform_real_distribution<double> dist(0.0, 1.0);
        std::generate(x.begin(), x.end(), [&]() { return dist(rng); });
        HIP_CHECK(hipMemcpy(x_d, x.data(), x.size() * sizeof(double), hipMemcpyHostToDevice));
        spmv(1.0, dA, x_d, vec_x, 0.0, vec_b, vec_recv, check_spmv_comm);

        double norm_b =
            sqrt(inner_product(dA.blas_handle, A.local_rows, b_d, b_d, check_allreduce_comm));
        if (rank == 0)
        {
            printf("norm b %e\n", norm_b);
        }

        Problem p = {&A,
                     &dA,
                     x_d,
                     b_d,
                     r_d,
                     vec_x,
                     vec_r,
                     vec_recv,
                     &check_spmv_comm,
                     &check_allreduce_comm,
                     norm_b};

        // Plain MPI, no MPI Advance
        if (rank == 0)
        {
            printf("Running plain MPI (no MPI Advance):\n");
        }
        run_cgd<SpMVCommMPIGPU, AllreduceComm>("MPI", p);

#ifdef MPIL
        // MPI Advance methods to test
        std::vector<std::string> spmv_names               = {"Standard", "Locality"};
        std::vector<NeighborAlltoallvMethod> spmv_methods = {NEIGHBOR_ALLTOALLV_GPU_STANDARD,
                                                             NEIGHBOR_ALLTOALLV_GPU_LOCALITY};
        std::vector<NeighborAlltoallvInitMethod> pers_spmv_methods = {
            NEIGHBOR_ALLTOALLV_INIT_GPU_STANDARD, NEIGHBOR_ALLTOALLV_INIT_GPU_LOCALITY};

        std::vector<std::string> allreduce_names       = {"PMPI",
                                                          "Recursive Doubling",
                                                          "Dissemination + Locality",
                                                          "Dissemination + ML",
                                                          "High-Radix"};
        std::vector<AllreduceMethod> allreduce_methods = {ALLREDUCE_PMPI,
                                                          ALLREDUCE_CTC_RECURSIVE_DOUBLING,
                                                          ALLREDUCE_CTC_DISSEMINATION_LOC,
                                                          ALLREDUCE_CTC_DISSEMINATION_ML,
                                                          ALLREDUCE_CTC_DISSEMINATION_RADIX};

        std::vector<std::string> pers_allreduce_names = {
            "Recursive Doubling", "Dissemination + Locality", "Dissemination + ML", "High-Radix"};
        std::vector<AllreduceInitMethod> pers_allreduce_methods = {
            ALLREDUCE_INIT_CTC_RECURSIVE_DOUBLING,
            ALLREDUCE_INIT_CTC_DISSEMINATION_LOC,
            ALLREDUCE_INIT_CTC_DISSEMINATION_ML,
            ALLREDUCE_INIT_CTC_DISSEMINATION_RADIX};

        auto set_spmv      = [&](int i) { MPIL_Set_alltoallv_neighbor_algorithm(spmv_methods[i]); };
        auto set_pers_spmv = [&](int i) {
            MPIL_Set_alltoallv_neighbor_init_algorithm(pers_spmv_methods[i]);
        };
        auto set_allreduce = [&](int j) { MPIL_Set_allreduce_algorithm(allreduce_methods[j]); };
        auto set_pers_allreduce = [&](int j) {
            MPIL_Set_allreduce_init_algorithm(pers_allreduce_methods[j]);
        };

        sweep<SpMVCommMPILGPU, AllreduceCommMPIL>(
            p, "Standard MPIL", spmv_names, set_spmv, allreduce_names, set_allreduce);
        sweep<SpMVCommMPILPersGPU, AllreduceCommMPIL>(
            p, "Persistent SpMVs", spmv_names, set_pers_spmv, allreduce_names, set_allreduce);
        sweep<SpMVCommMPILGPU, AllreduceCommMPILPers>(p,
                                                      "Persistent Allreduce",
                                                      spmv_names,
                                                      set_spmv,
                                                      pers_allreduce_names,
                                                      set_pers_allreduce);
        sweep<SpMVCommMPILPersGPU, AllreduceCommMPILPers>(p,
                                                          "Persistent SpMVs and Allreduce",
                                                          spmv_names,
                                                          set_pers_spmv,
                                                          pers_allreduce_names,
                                                          set_pers_allreduce);
#endif

        ROCSPARSE_CHECK(rocsparse_destroy_dnvec_descr(vec_x));
        ROCSPARSE_CHECK(rocsparse_destroy_dnvec_descr(vec_b));
        ROCSPARSE_CHECK(rocsparse_destroy_dnvec_descr(vec_r));
        ROCSPARSE_CHECK(rocsparse_destroy_dnvec_descr(vec_recv));
        HIP_CHECK(hipFree(x_d));
        HIP_CHECK(hipFree(b_d));
        HIP_CHECK(hipFree(r_d));
        if (sendbuf)
        {
            HIP_CHECK(hipFree(sendbuf));
        }
        if (recvbuf)
        {
            HIP_CHECK(hipFree(recvbuf));
        }
    }

    free_gpu_par_mat(dA);

#ifdef MPIL
    MPIL_Finalize();
#endif
    MPI_Finalize();
    return 0;
}
