#ifndef ABCG_GPU_SPMV_COMM_MPIL_PERS_GPU_HPP
#define ABCG_GPU_SPMV_COMM_MPIL_PERS_GPU_HPP

#include <vector>

#include "gpu/comm/spmv_comm_gpu.hpp"
#include "locality_aware.h"

// Persistent MPI Advance neighbor exchange of device buffers. Mirrors SpMVCommMPILPers.
class SpMVCommMPILPersGPU : public SpMVCommGPU
{
  public:
    SpMVCommMPILPersGPU() : SpMVCommGPU()
    {
        spmv_req = NULL;
    }

    ~SpMVCommMPILPersGPU()
    {
        if (spmv_req)
        {
            MPIL_Request_free(&spmv_req);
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
        MPIL_Topo* mpil_topo;

        MPIL_Topo_init(A->recv_comm.n_msgs,
                       A->recv_comm.procs.data(),
                       MPI_UNWEIGHTED,
                       A->send_comm.n_msgs,
                       A->send_comm.procs.data(),
                       MPI_UNWEIGHTED,
                       mpil_info,
                       &mpil_topo);
        std::vector<long> global_send_idx(A->send_comm.size_msgs);
        for (int i = 0; i < A->send_comm.size_msgs; i++)
        {
            global_send_idx[i] = A->send_comm.idx[i] + A->first_row;
        }
        MPIL_Neighbor_alltoallv_init_ext_topo(sendbuf,
                                              A->send_comm.counts.data(),
                                              A->send_comm.ptr.data(),
                                              global_send_idx.data(),
                                              MPI_DOUBLE,
                                              recvbuf,
                                              A->recv_comm.counts.data(),
                                              A->recv_comm.ptr.data(),
                                              A->off_proc_columns.data(),
                                              MPI_DOUBLE,
                                              mpil_topo,
                                              MPIL_COMM_WORLD,
                                              mpil_info,
                                              &spmv_req);

        MPIL_Info_free(&mpil_info);
        MPIL_Topo_free(&mpil_topo);
    }

    void start()
    {
        MPIL_Start(spmv_req);
    }

    void wait()
    {
        MPIL_Wait(spmv_req, MPI_STATUS_IGNORE);
    }

  private:
    MPIL_Request* spmv_req;
};

#endif