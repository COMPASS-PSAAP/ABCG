#ifndef ABCG_GPU_CGD_HEADER
#define ABCG_GPU_CGD_HEADER

#include <rocblas/rocblas.h>
#include <rocsparse/rocsparse.h>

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

#endif