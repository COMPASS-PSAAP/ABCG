#ifndef ABCG_GPU_SPMV_COMM_GPU_HPP
#define ABCG_GPU_SPMV_COMM_GPU_HPP

#include "gpu/cgd.hpp"
#include "gpu/sparse_mat_gpu.hpp"
#include "sparse_mat.hpp"

// Shared state and packing for the GPU halo exchange classes. The send and receive buffers are
// device pointers. Derived classes provide init(), start() and wait().
class SpMVCommGPU
{
  public:
    SpMVCommGPU()
    {
        A       = NULL;
        dA      = NULL;
        sendbuf = NULL;
        recvbuf = NULL;
    }

    void init(ParMat& A_in, GPUParMat& dA_in, double* sbuf_d, double* rbuf_d)
    {
        A       = &A_in;
        dA      = &dA_in;
        sendbuf = sbuf_d;
        recvbuf = rbuf_d;
    }

    // Gather the values other ranks need into the send buffer, then wait for the GPU.
    void pack(const double* x_d)
    {
        if (A->send_comm.size_msgs)
        {
            launch_pack(x_d, dA->d_send_idx, sendbuf, A->send_comm.size_msgs);
            HIP_CHECK(hipStreamSynchronize(0));
        }
    }

    double* get_recvbuf()
    {
        return recvbuf;
    }

  protected:
    ParMat* A;
    GPUParMat* dA;
    double* sendbuf;
    double* recvbuf;
};

#endif