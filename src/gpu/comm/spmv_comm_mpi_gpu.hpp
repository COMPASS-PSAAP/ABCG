#ifndef ABCG_GPU_SPMV_COMM_MPI_GPU_HPP
#define ABCG_GPU_SPMV_COMM_MPI_GPU_HPP

#include "gpu/comm/spmv_comm_gpu.hpp"
#include "mpi.h"

// Plain MPI neighbor exchange of device buffers. Needs GPU-aware MPI. Mirrors SpMVComm.
class SpMVCommMPIGPU : public SpMVCommGPU
{
  public:
    SpMVCommMPIGPU() : SpMVCommGPU()
    {
        spmv_req = NULL;
        n        = 0;
    }

    ~SpMVCommMPIGPU()
    {
        if (spmv_req)
        {
            delete[] spmv_req;
        }
    }

    void init(ParMat& A_in, GPUParMat& dA_in, double* sbuf_d, double* rbuf_d)
    {
        SpMVCommGPU::init(A_in, dA_in, sbuf_d, rbuf_d);
        n        = A->recv_comm.n_msgs + A->send_comm.n_msgs;
        spmv_req = new MPI_Request[n];
    }

    void start()
    {
        int proc, start, end;
        int tag = 0;

        for (int i = 0; i < A->recv_comm.n_msgs; i++)
        {
            proc  = A->recv_comm.procs[i];
            start = A->recv_comm.ptr[i];
            end   = A->recv_comm.ptr[i + 1];
            MPI_Irecv(&(recvbuf[start]),
                      (int)(end - start),
                      MPI_DOUBLE,
                      proc,
                      tag,
                      MPI_COMM_WORLD,
                      &(spmv_req[i]));
        }

        for (int i = 0; i < A->send_comm.n_msgs; i++)
        {
            proc  = A->send_comm.procs[i];
            start = A->send_comm.ptr[i];
            end   = A->send_comm.ptr[i + 1];
            MPI_Isend(&(sendbuf[start]),
                      (int)(end - start),
                      MPI_DOUBLE,
                      proc,
                      tag,
                      MPI_COMM_WORLD,
                      &(spmv_req[A->recv_comm.n_msgs + i]));
        }
    }

    void wait()
    {
        if (n)
        {
            MPI_Waitall(n, spmv_req, MPI_STATUSES_IGNORE);
        }
    }

  private:
    MPI_Request* spmv_req;
    int n;
};

#endif
