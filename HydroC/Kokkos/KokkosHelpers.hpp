//
// Small Kokkos helper layer for the Hydro Kokkos+MPI port.
//
// It replaces the SYCL facilities used by the port's ancestor
// (HydroSyclMPI):
//   - hmin/hmax: generic min/max usable inside kernels (sycl::min/max were
//     also used on integers, Kokkos::fmin/fmax are floating point only);
//   - hydroCopyBytesToDevice/hydroCopyBytesToHost: raw byte transfers
//     between host memory and the execution space's memory space, the
//     equivalent of sycl's handler.memcpy().
//

#ifndef KOKKOSHELPERS_H
#define KOKKOSHELPERS_H

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <cstdint>

// NOTE: the natural implementation `return a < b ? a : b;` with a
// `decltype(a < b ? a : b)` trailing return type is miscompiled by g++ 8.3.0
// at -O3 on this machine: the call is folded to the value of the comparison
// itself (hmax(2.0, 3.0) returned 0; runtime calls returned uninitialized
// garbage - see TestKokkos/test_hmax.cpp). The if/return form with an
// arithmetic decltype avoids it.
template <typename T, typename U>
KOKKOS_INLINE_FUNCTION auto hmin(T a, U b) -> decltype(a + b) {
    if (a < b)
        return a;
    return b;
}

template <typename T, typename U>
KOKKOS_INLINE_FUNCTION auto hmax(T a, U b) -> decltype(a + b) {
    if (a > b)
        return a;
    return b;
}

// The memory space in which the "device" arrays (SoaDevice, Array2D, ...)
// live. With the Kokkos OpenMP/Serial backends this is the host space, with
// the CUDA backend it is the GPU space.
using HydroDeviceSpace = Kokkos::DefaultExecutionSpace::memory_space;

inline void hydroCopyBytesToDevice(void *dst, const void *src, size_t bytes) {
    if (bytes == 0)
        return;
    Kokkos::View<unsigned char *, HydroDeviceSpace, Kokkos::MemoryUnmanaged> dview(
        reinterpret_cast<unsigned char *>(dst), bytes);
    Kokkos::View<const unsigned char *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> hview(
        reinterpret_cast<const unsigned char *>(src), bytes);
    Kokkos::deep_copy(dview, hview);
}

inline void hydroCopyBytesToHost(void *dst, const void *src, size_t bytes) {
    if (bytes == 0)
        return;
    Kokkos::View<const unsigned char *, HydroDeviceSpace, Kokkos::MemoryUnmanaged> sview(
        reinterpret_cast<const unsigned char *>(src), bytes);
    Kokkos::View<unsigned char *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged> hview(
        reinterpret_cast<unsigned char *>(dst), bytes);
    Kokkos::deep_copy(hview, sview);
}

#endif // KOKKOSHELPERS_H
