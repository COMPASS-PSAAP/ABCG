#ifndef ABCG_GPU_SPMV_COMM_MPIL_GPU_HPP
#define ABCG_GPU_SPMV_COMM_MPIL_GPU_HPP

#include "gpu/comm/spmv_comm_gpu.hpp"
#include "locality_aware.h"

// Non-persistent MPI Advance neighbor exchange of device buffers. Mirrors SpMVCommMPIL: the
// topology is built once in init(), the whole exchange happens in start(), wait() is empty.
class SpMVCommMPILGPU : public SpMVCommGPU
{
  public:
    SpMVCommMPILGPU() : SpMVCommGPU()
    {
        mpil_topo = NULL;
    }

    ~SpMVCommMPILGPU()
    {
        if (mpil_topo)
        {
            MPIL_Topo_free(&mpil_topo);
        }
    }

    void init(ParMat& A_in, GPUParMat& dA_in, double* sbuf_d, double* rbuf_d)
    {
        SpMVCommGPU::init(A_in, dA_in, sbuf_d, rbuf_d);

        if (MPIL_COMM_WORLD == NULL)
        {
            printf("MPIL_COMM_WORLD is not set. Call MPIL_Init(MPI_COMM_WORLD) first.\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        MPIL_Info* mpil_info;
        MPIL_Info_init(&mpil_info);

        MPIL_Topo_init(A->recv_comm.n_msgs,
                       A->recv_comm.procs.data(),
                       MPI_UNWEIGHTED,
                       A->send_comm.n_msgs,
                       A->send_comm.procs.data(),
                       MPI_UNWEIGHTED,
                       mpil_info,
                       &mpil_topo);

        MPIL_Info_free(&mpil_info);
    }

    void start()
    {
        MPIL_Neighbor_alltoallv_topo(sendbuf,
                                     A->send_comm.counts.data(),
                                     A->send_comm.ptr.data(),
                                     MPI_DOUBLE,
                                     recvbuf,
                                     A->recv_comm.counts.data(),
                                     A->recv_comm.ptr.data(),
                                     MPI_DOUBLE,
                                     mpil_topo,
                                     MPIL_COMM_WORLD);
    }

    void wait() {}

  private:
    MPIL_Topo* mpil_topo;
};

#endif