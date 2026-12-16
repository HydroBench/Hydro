//
// ParallelInfo
// Give information about the parallel environnement MPI + Kokkos
//
// A singleton
//

#include "ParallelInfo.hpp"
#include "ParallelInfoOpaque.hpp"

#include <cstdlib>
#include <iostream>

#ifdef MPI_ON
#include <mpi.h>
#endif

#include <Kokkos_Core.hpp>

void ParallelInfo::init(int &argc, char **&argv, bool verbosity)

{
    ParallelInfo &inst = GetInstance();
    inst.m_verbosity = verbosity;

#ifdef MPI_ON

    MPI_Init(&argc, &argv);

    int nproc, mype;
    MPI_Comm_size(MPI_COMM_WORLD, &nproc);
    MPI_Comm_rank(MPI_COMM_WORLD, &mype);
    inst.m_nProc = nproc;
    inst.m_myPe = mype;
#else
    inst.m_myPe = 0;
    inst.m_nProc = 1;
#endif

    // Kokkos replaces the SYCL queue: the execution space (and its memory
    // space) is selected here, once per process. Control it with the usual
    // Kokkos/OpenMP environment variables (OMP_NUM_THREADS, ...).

    Kokkos::initialize(Kokkos::InitializationSettings());

    inst.m_opaque = new ParallelInfoOpaque;

    Kokkos::DefaultExecutionSpace exec;
    inst.m_nWorkers = exec.concurrency();

    if (inst.m_myPe == 0 && inst.m_verbosity) {
        std::cerr << "Kokkos execution" << std::endl;
        std::cerr << "Running on " << exec.name() << ", " << inst.m_nWorkers << " workers"
                  << std::endl;
        Kokkos::print_configuration(std::cerr);
    }
}

void ParallelInfo::end() {

    Kokkos::finalize();
}
