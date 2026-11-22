#include "gpu/cgd.hpp"

#include "gpu/sparse_mat_gpu.hpp"
#include "gpu/utils.hpp"
#include "locality_aware.h"

__global__ void pack_kernel(const double* __restrict__ x,
                            const int* __restrict__ idx,
                            double* __restrict__ packed_buf,
                            int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
    {
        packed_buf[i] = x[idx[i]];
    }
}

void launch_pack(const double* x_d, const int* idx_d, double* packed_buf, int n)
{
    if (n <= 0)
    {
        return;
    }
    dim3 threads(256);
    dim3 blocks((n + threads.x - 1) / threads.x);
    pack_kernel<<<blocks, threads, 0, 0>>>(x_d, idx_d, packed_buf, n);
}

void spmv(rocsparse_handle handle,
          rocsparse_spmat_descr A,
          double alpha,
          rocsparse_dnvec_descr x,
          double beta,
          rocsparse_dnvec_descr y,
          size_t buf_size,
          void* buffer)
{
    ROCSPARSE_CHECK(rocsparse_spmv(handle,
                                   rocsparse_operation_none,
                                   &alpha,
                                   A,
                                   x,
                                   &beta,
                                   y,
                                   rocsparse_datatype_f64_r,
                                   rocsparse_spmv_alg_default,
                                   rocsparse_spmv_stage_compute,
                                   &buf_size,
                                   buffer));
}

static void init_spmv_buffer(rocsparse_handle handle,
                             GPUMat& M,
                             rocsparse_dnvec_descr vec_in,
                             rocsparse_dnvec_descr vec_out)
{
    const double one  = 1.0;
    const double zero = 0.0;
    ROCSPARSE_CHECK(rocsparse_spmv(handle,
                                   rocsparse_operation_none,
                                   &one,
                                   M.descr,
                                   vec_in,
                                   &zero,
                                   vec_out,
                                   rocsparse_datatype_f64_r,
                                   rocsparse_spmv_alg_default,
                                   rocsparse_spmv_stage_buffer_size,
                                   &M.buf_size,
                                   NULL));
    if (M.buf_size && !M.buffer)
    {
        HIP_CHECK(hipMalloc(&M.buffer, M.buf_size));
    }
}

void init_spmv_buffers(GPUParMat& A,
                       rocsparse_dnvec_descr vec_x,
                       rocsparse_dnvec_descr vec_b,
                       rocsparse_dnvec_descr vec_recv)
{
    init_spmv_buffer(A.sparse_handle, A.d_on_proc, vec_x, vec_b);
    init_spmv_buffer(A.sparse_handle, A.d_off_proc, vec_recv, vec_b);
}