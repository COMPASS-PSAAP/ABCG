#ifndef ABCG_GPU_SPARSE_MAT_GPU_HPP
#define ABCG_GPU_SPARSE_MAT_GPU_HPP

#include <rocblas/rocblas.h>
#include <rocsparse/rocsparse.h>

#include "gpu/utils.hpp"
#include "sparse_mat.hpp"

// One CSR matrix on the GPU, plus its rocSPARSE descriptor and SpMV work buffer.
struct GPUMat
{
    int* rowptr;
    int* col_idx;
    double* data;
    int n_rows;
    int n_cols;
    int nnz;
    rocsparse_spmat_descr descr;
    size_t buf_size;
    void* buffer;
};

// GPU-side state for a ParMat: both matrices, the device copy of the send indices, and the
// library handles. The host ParMat is left untouched.
struct GPUParMat
{
    GPUMat d_on_proc;
    GPUMat d_off_proc;
    int* d_send_idx;
    rocsparse_handle sparse_handle;
    rocblas_handle blas_handle;
};

inline void copy_to_device(const Mat& h, GPUMat& d)
{
    d.n_rows   = h.n_rows;
    d.n_cols   = h.n_cols;
    d.nnz      = h.nnz;
    d.buf_size = 0;
    d.buffer   = NULL;
    HIP_CHECK(hipMalloc(&d.rowptr, (d.n_rows + 1) * sizeof(int)));
    HIP_CHECK(hipMalloc(&d.col_idx, d.nnz * sizeof(int)));
    HIP_CHECK(hipMalloc(&d.data, d.nnz * sizeof(double)));
    HIP_CHECK(
        hipMemcpy(d.rowptr, h.rowptr.data(), (d.n_rows + 1) * sizeof(int), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d.col_idx, h.col_idx.data(), d.nnz * sizeof(int), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d.data, h.data.data(), d.nnz * sizeof(double), hipMemcpyHostToDevice));

    ROCSPARSE_CHECK(rocsparse_create_csr_descr(&d.descr,
                                               d.n_rows,
                                               d.n_cols,
                                               d.nnz,
                                               d.rowptr,
                                               d.col_idx,
                                               d.data,
                                               rocsparse_indextype_i32,
                                               rocsparse_indextype_i32,
                                               rocsparse_index_base_zero,
                                               rocsparse_datatype_f64_r));
}

inline void copy_to_device(const ParMat& A, GPUParMat& d)
{
    ROCSPARSE_CHECK(rocsparse_create_handle(&d.sparse_handle));
    ROCBLAS_CHECK(rocblas_create_handle(&d.blas_handle));

    copy_to_device(A.on_proc, d.d_on_proc);
    copy_to_device(A.off_proc, d.d_off_proc);

    d.d_send_idx = NULL;
    if (A.send_comm.size_msgs)
    {
        HIP_CHECK(hipMalloc(&d.d_send_idx, A.send_comm.size_msgs * sizeof(int)));
        HIP_CHECK(hipMemcpy(d.d_send_idx,
                            A.send_comm.idx.data(),
                            A.send_comm.size_msgs * sizeof(int),
                            hipMemcpyHostToDevice));
    }
}

inline void free_gpu_mat(GPUMat& d)
{
    ROCSPARSE_CHECK(rocsparse_destroy_spmat_descr(d.descr));
    HIP_CHECK(hipFree(d.rowptr));
    HIP_CHECK(hipFree(d.col_idx));
    HIP_CHECK(hipFree(d.data));
    if (d.buffer)
    {
        HIP_CHECK(hipFree(d.buffer));
    }
}

inline void free_gpu_par_mat(GPUParMat& d)
{
    free_gpu_mat(d.d_on_proc);
    free_gpu_mat(d.d_off_proc);
    if (d.d_send_idx)
    {
        HIP_CHECK(hipFree(d.d_send_idx));
    }
    ROCSPARSE_CHECK(rocsparse_destroy_handle(d.sparse_handle));
    ROCBLAS_CHECK(rocblas_destroy_handle(d.blas_handle));
}

#endif