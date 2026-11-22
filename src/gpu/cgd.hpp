#ifndef ABCG_GPU_CGD_HEADER
#define ABCG_GPU_CGD_HEADER

#include <rocblas/rocblas.h>
#include <rocsparse/rocsparse.h>

#include <cmath>

#include "gpu/sparse_mat_gpu.hpp"
#include "gpu/utils.hpp"

// Launch the pack kernel on stream 0: packed_buf[i] = x_d[idx_d[i]] for i < n.
// Does not synchronize; the caller does.
void launch_pack(const double* x_d, const int* idx_d, double* packed_buf, int n);

// rocSPARSE SpMV compute stage: y = alpha * A * x + beta * y.
void spmv(rocsparse_handle handle,
          rocsparse_spmat_descr A,
          double alpha,
          rocsparse_dnvec_descr x,
          double beta,
          rocsparse_dnvec_descr y,
          size_t buf_size,
          void* buffer);

// Ask rocSPARSE how big the SpMV work buffers are and allocate them, for the on-proc matrix
// (input vec_x) and the off-proc matrix (input vec_recv). Output is vec_b for both.
void init_spmv_buffers(GPUParMat& A,
                       rocsparse_dnvec_descr vec_x,
                       rocsparse_dnvec_descr vec_b,
                       rocsparse_dnvec_descr vec_recv);

// Parallel inner product: local dot product on the GPU, then the allreduce comm object.
template <typename AComm>
double inner_product(
    rocblas_handle handle, int n, const double* a_d, const double* b_d, AComm& comm)
{
    double local_sum = 0.0;
    ROCBLAS_CHECK(rocblas_ddot(handle, n, a_d, 1, b_d, 1, &local_sum));
    HIP_CHECK(hipStreamSynchronize(0));

    comm.set_local_sum(local_sum);
    comm.start();
    comm.wait();
    return comm.get_global_sum();
}

// Parallel SpMV: b = alpha * A * x + beta * b. Pack, start the halo exchange, multiply the on-proc
// part while it is in flight, wait, then multiply the off-proc part using the received values.
template <typename SComm>
void spmv(double alpha,
          GPUParMat& A,
          double* x_d,
          rocsparse_dnvec_descr vec_x,
          double beta,
          rocsparse_dnvec_descr vec_b,
          rocsparse_dnvec_descr vec_recv,
          SComm& comm)
{
    comm.pack(x_d);

    comm.start();

    spmv(A.sparse_handle,
         A.d_on_proc.descr,
         alpha,
         vec_x,
         beta,
         vec_b,
         A.d_on_proc.buf_size,
         A.d_on_proc.buffer);

    comm.wait();

    spmv(A.sparse_handle,
         A.d_off_proc.descr,
         alpha,
         vec_recv,
         1.0,
         vec_b,
         A.d_off_proc.buf_size,
         A.d_off_proc.buffer);
    HIP_CHECK(hipStreamSynchronize(0));
}

// Conjugate gradient on the GPU, solving A x = b. Same algorithm and loop as CG in cg.hpp, but
// x_d and b_d are device pointers and the vector math runs on the GPU. The halo exchange and the
// allreduce are chosen by the template arguments, for example
//     CGd<SpMVCommMPILPersGPU, AllreduceCommMPILPers>(A, dA, x_d, b_d);
// x_d holds the initial guess (the caller zeroes it). Returns the iteration count.
template <typename SComm, typename AComm>
int CGd(ParMat& A, GPUParMat& dA, double* x_d, double* b_d, int max_iters = 500, double tol = 1e-06)
{
    const double one = 1.0;

    // CG vectors and halo exchange buffers, all on the device
    double *r, *p, *Ap;
    double* sendbuf = NULL;
    double* recvbuf = NULL;
    HIP_CHECK(hipMalloc((void**)&r, A.local_rows * sizeof(double)));
    HIP_CHECK(hipMalloc((void**)&p, A.local_rows * sizeof(double)));
    HIP_CHECK(hipMalloc((void**)&Ap, A.local_rows * sizeof(double)));
    if (A.send_comm.size_msgs)
    {
        HIP_CHECK(hipMalloc((void**)&sendbuf, A.send_comm.size_msgs * sizeof(double)));
    }
    if (A.recv_comm.size_msgs)
    {
        HIP_CHECK(hipMalloc((void**)&recvbuf, A.recv_comm.size_msgs * sizeof(double)));
    }

    // rocSPARSE vector descriptors
    rocsparse_dnvec_descr vec_x, vec_r, vec_p, vec_Ap, vec_recv;
    ROCSPARSE_CHECK(
        rocsparse_create_dnvec_descr(&vec_x, A.local_cols, x_d, rocsparse_datatype_f64_r));
    ROCSPARSE_CHECK(
        rocsparse_create_dnvec_descr(&vec_r, A.local_rows, r, rocsparse_datatype_f64_r));
    ROCSPARSE_CHECK(
        rocsparse_create_dnvec_descr(&vec_p, A.local_rows, p, rocsparse_datatype_f64_r));
    ROCSPARSE_CHECK(
        rocsparse_create_dnvec_descr(&vec_Ap, A.local_rows, Ap, rocsparse_datatype_f64_r));
    ROCSPARSE_CHECK(rocsparse_create_dnvec_descr(
        &vec_recv, A.recv_comm.size_msgs, recvbuf, rocsparse_datatype_f64_r));

    // SpMV work buffers (allocated once per matrix)
    init_spmv_buffers(dA, vec_x, vec_r, vec_recv);

    int iter = 0;
    {
        // The comm objects live in this scope so their MPI Advance requests are freed
        // before the device buffers.
        double local_sum, global_sum;
        SComm spmv_comm;
        AComm allreduce_comm;
        spmv_comm.init(A, dA, sendbuf, recvbuf);
        allreduce_comm.init(&local_sum, &global_sum);

        int recompute_r;
        double alpha, neg_alpha, beta;
        double rr_inner, next_inner, App_inner;
        double norm_r;

        // r0 = b - A * x0
        HIP_CHECK(
            hipMemcpyAsync(r, b_d, A.local_rows * sizeof(double), hipMemcpyDeviceToDevice, 0));
        HIP_CHECK(hipStreamSynchronize(0));
        spmv(-1.0, dA, x_d, vec_x, 1.0, vec_r, vec_recv, spmv_comm);

        // p0 = r0
        HIP_CHECK(hipMemcpyAsync(p, r, A.local_rows * sizeof(double), hipMemcpyDeviceToDevice, 0));
        HIP_CHECK(hipStreamSynchronize(0));

        // Find initial (r, r) and residual
        rr_inner = inner_product(dA.blas_handle, A.local_rows, r, r, allreduce_comm);
        norm_r   = sqrt(rr_inner);

        // Scale tolerance by norm_r
        if (norm_r != 0.0)
        {
            tol = tol * norm_r;
        }

        // How often should r be recomputed
        recompute_r = 8;
        iter        = 0;

        // Main CG Loop
        while (norm_r > tol && iter < max_iters)
        {
            // alpha_i = (r_i, r_i) / (A*p_i, p_i)
            spmv(1.0, dA, p, vec_p, 0.0, vec_Ap, vec_recv, spmv_comm);
            App_inner = inner_product(dA.blas_handle, A.local_rows, Ap, p, allreduce_comm);
            if (App_inner < 0.0)
            {
                printf("Indefinite matrix detected in CG! Aborting...\n");
                MPI_Abort(MPI_COMM_WORLD, -1);
            }
            alpha = rr_inner / App_inner;

            // x_{i+1} = x_i + alpha_i * p_i
            ROCBLAS_CHECK(rocblas_daxpy(dA.blas_handle, A.local_rows, &alpha, p, 1, x_d, 1));
            HIP_CHECK(hipStreamSynchronize(0));

            if ((iter % recompute_r) && iter > 0)
            {
                neg_alpha = -1.0 * alpha;
                ROCBLAS_CHECK(rocblas_daxpy(dA.blas_handle, A.local_rows, &neg_alpha, Ap, 1, r, 1));
                HIP_CHECK(hipStreamSynchronize(0));
            }
            else
            {
                HIP_CHECK(hipMemcpyAsync(
                    r, b_d, A.local_rows * sizeof(double), hipMemcpyDeviceToDevice, 0));
                HIP_CHECK(hipStreamSynchronize(0));
                spmv(-1.0, dA, x_d, vec_x, 1.0, vec_r, vec_recv, spmv_comm);
            }

            next_inner = inner_product(dA.blas_handle, A.local_rows, r, r, allreduce_comm);
            beta       = next_inner / rr_inner;

            ROCBLAS_CHECK(rocblas_dscal(dA.blas_handle, A.local_rows, &beta, p, 1));
            ROCBLAS_CHECK(rocblas_daxpy(dA.blas_handle, A.local_rows, &one, r, 1, p, 1));
            HIP_CHECK(hipStreamSynchronize(0));

            // Update next inner product
            rr_inner = next_inner;
            norm_r   = sqrt(rr_inner);

            iter++;
        }
    }

    ROCSPARSE_CHECK(rocsparse_destroy_dnvec_descr(vec_x));
    ROCSPARSE_CHECK(rocsparse_destroy_dnvec_descr(vec_r));
    ROCSPARSE_CHECK(rocsparse_destroy_dnvec_descr(vec_p));
    ROCSPARSE_CHECK(rocsparse_destroy_dnvec_descr(vec_Ap));
    ROCSPARSE_CHECK(rocsparse_destroy_dnvec_descr(vec_recv));

    HIP_CHECK(hipFree(r));
    HIP_CHECK(hipFree(p));
    HIP_CHECK(hipFree(Ap));
    if (sendbuf)
    {
        HIP_CHECK(hipFree(sendbuf));
    }
    if (recvbuf)
    {
        HIP_CHECK(hipFree(recvbuf));
    }

    return iter;
}

#endif
