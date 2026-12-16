#include "Domain.hpp"
#include "ParallelInfo.hpp"

#ifdef MPI_ON
#include <mpi.h>
#endif

#include <assert.h>
#include <cmath>
#include <iostream>

using namespace std;

int main(int argc, char **argv) {

    Domain *domain = new Domain(argc, argv);

    if (domain->isStopped()) {
#ifdef MPI_ON
        MPI_Barrier(MPI_COMM_WORLD);
#endif
        delete domain;
        ParallelInfo::end(); // Kokkos::finalize()
#ifdef MPI_ON
        MPI_Finalize();
        cout << "Hydroc: computation already finished" << endl;
        exit(1);
#endif
    }
    domain->compute();
#ifdef MPI_ON
    MPI_Barrier(MPI_COMM_WORLD);
#endif

    if (ParallelInfo::mype() == 0)
        cout << "Hydro: done." << endl;

    // the Domain destructor releases all Kokkos device allocations, it must
    // run before Kokkos::finalize()
    delete domain;
    ParallelInfo::end(); // Kokkos::finalize()

#ifdef MPI_ON
    MPI_Finalize();
#endif
    exit(0);
}
