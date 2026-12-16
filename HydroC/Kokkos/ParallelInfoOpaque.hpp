//
// Describes the ParallelInfoOpaque used in ParallelInfo for this implementation
//
// In the SYCL version this class held the sycl::queue. With Kokkos there is
// no queue object: the execution space and its memory space are selected once
// at Kokkos::initialize() time (see ParallelInfo::init) and the Kokkos API is
// queue free. The class is kept so that ParallelInfo's interface is unchanged;
// it exposes the default execution space for anyone needing an explicit one.
//

#ifndef PARALLELINFOOPAQUE_H
#define PARALLELINFOOPAQUE_H

#include <Kokkos_Core.hpp>

class ParallelInfoOpaque {
  public:
    Kokkos::DefaultExecutionSpace m_exec;
};

#endif
