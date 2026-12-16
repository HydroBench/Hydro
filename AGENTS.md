* To keep track of agents action

# Hydro — agent work log

## 2026-12-16 — Kokkos+MPI port of Hydro (HydroC/Kokkos)

Goal: new port of Hydro using Kokkos + MPI targeting GPUs, living in
`HydroC/Kokkos`, derived from `HydroSyclMPI` (the SYCL port of the
coarse-grain C++ version). First milestone: build + validation on CPU with
the OpenMP backend (GPU not available today).

### What was done

- Copied `HydroSyclMPI` -> `HydroC/Kokkos` and replaced the SYCL layer:
  - `ParallelInfo::init/end` now call `Kokkos::initialize/finalize`.
    `end()` is called from `main.cpp` AFTER `delete domain` so that all
    kokkos_malloc allocations are freed before finalize.
  - `ParallelInfoOpaque` no longer holds a `sycl::queue`.
  - `SoaDevice/Array2D/Array1D` keep their raw-pointer layout (Tile
    objects are still byte-copied into device memory); allocation now via
    `Kokkos::kokkos_malloc/kokkos_free` in the default execution space
    memory space. Move-assignment releases the previous allocation so the
    global `onHost.m_uold` can be released in the Domain destructor
    (`onHost.m_uold = SoaDevice<real_t>()`).
  - New `KokkosHelpers.hpp`: `hmin/hmax` (mixed int/real, usable inside
    kernels), `hydroCopyBytesToDevice/ToHost` (unmanaged Views +
    `deep_copy`; replaces `handler.memcpy`).
  - `SYCL_EXTERNAL` -> `KOKKOS_FUNCTION`; `sycl::min/max/abs/sqrt` ->
    `hmin/hmax/Kokkos::fabs/Kokkos::sqrt` (mechanical sed on Tile.cpp,
    Tile.hpp, Tile_Shared_Variables.*).
  - Kernels: `Domain_Compute.cpp` -> tile-parallel
    `Kokkos::parallel_for` plus `parallel_reduce` with `Kokkos::Min` for
    the time step; `Domain_compute_StepbyStep.cpp` ->
    `MDRangePolicy<Rank<3>>` over (tile, cell, cell), the lambda indices
    map positionally to the old SYCL global ids (0,1,2); `Kokkos::Max`
    reduce for its dt variant; `single_task` -> `parallel_for(1,...)`.
  - `Domain.cpp`: tiles + TilesSharedVariables allocated with
    kokkos_malloc and byte-copied to the device space; destructor frees
    them via kokkos_free. `Domain_Compute.cpp`: `m_numThreads` (member
    that does not exist, was hidden behind `#ifdef _OPENMP` which is now
    defined because we compile with -fopenmp) -> `m_nbWorkItems`.
  - `Soa.cpp`: dropped unused `CL/sycl` + `ParallelInfoOpaque` includes.
  - Makefile: `ARCHEXT=kokkos`, `KOKKOS=O` -> includes `make.kokkos`
    (mpicxx/g++, `-std=c++17 -fopenmp`, `-I$(KOKKOSHOME)/include`, links
    `-lkokkoscore -lkokkoscontainers -lkokkossimd -lhwloc -ldl`; hwloc
    lib dir is found from the loaded module or ldconfig).
  - New README (build/run instructions, GPU caveat) and `input.test`
    (128x128, tilesize 28, testcase 0, nstepmax 3, chkpt 1).

### Bugs found and fixed during CPU validation

1. **g++ 8.3.0 -O3 miscompiles the hmin/hmax templates.** The natural
   port of sycl::min/max —
   `template<T,U> auto hmax(T a, U b) -> decltype(a > b ? a : b)
   { return a > b ? a : b; }` — is miscompiled by the ccc g++ 8.3.0 at
   -O3: with constant arguments the call is folded to the value of the
   comparison itself (`hmax(2.0, 3.0)` returns 0), and inside the Hydro
   translation units calls with runtime arguments returned uninitialized
   garbage. This silently corrupted every min/max in the tile kernels:
   the initial time step was garbage (`localDt = 2.1e-317`, the
   `assert(m_dt > 1.e-15)` fired) and `compute_dt` produced 4.9e-324-like
   subnormals. Reproducer: `TestKokkos/test_hmax.cpp` (correct at -O0,
   broken at -O3). Fix in `KokkosHelpers.hpp`: if/return body plus
   `decltype(a + b)` trailing return. The Kokkos reductions themselves
   were innocent — all reduce forms verified by
   `TestKokkos/testreduce.cpp`.

2. **Stale array views in `Tile::compute_dt` — upstream bug (also
   present in HydroSyclMPI).** The RArray2D views of the tile work
   arrays were created BEFORE the Y_SCAN->X_SCAN entry swap, so they
   captured the Y-scan row pitch (`y*m_w`) while the extends used below
   were X-scan. For non-square tiles (edge tiles, i.e. when
   `nx % tilesize != 0` — here 128 = 4*28+16, so the last tiles are 16
   cells wide) the row pointers overran the SoaDevice planes and wrote
   past the end of the buffer, corrupting the Kokkos allocation header
   of the neighbouring array. Symptom: the run itself completed, but
   teardown aborted with `kokkos_free -> SharedAllocationRecordCommon<
   Host>::get_record() ERROR` or segfaulted near address 0x8. Located
   with valgrind (invalid write of size 8 in `compute_dt_loop1OnRow`).
   Fix: create the views AFTER the swap in `Tile.cpp` (with a comment
   explaining why). The same fix has since been applied to
   HydroSyclMPI ("Correct stale tile views in compute_dt
   (HydroSyclMPI)", not build-verifiable on the login node - no DPC++
   toolchain there; verified by diff against the Kokkos fix). The bug
   only bites when the grid does not divide evenly into tiles.

### CPU validation results (OpenMP backend, 1 rank, login node)

- `TestKokkos/run1` — tile-parallel path (`input.test`): exit 0, 3
  iterations, Continue.dump written, clean teardown ("Hydro: done.").
- `TestKokkos/run2` — same input + `stepbystep=1` (per-cell kernels):
  exit 0, 3 iterations.
- Cross-check of the two paths: identical Dt at every iteration
  (0.00133631, 0.00133631, 0.00303653) and the uold region of the two
  Continue.dumps is BIT-IDENTICAL. The remaining dump differences are
  heap addresses stored in the checkpoint header and residue of the
  scratch work arrays (c/e) last written by different kernels in the
  two paths — expected, not physics data.
- valgrind: no invalid writes remain. Two known benign leftovers:
  - one invalid READ of 8 bytes (exactly 0 bytes after a tile SoaDevice)
    in `Tile::qleftright()`/`qleftrOnRow` (`pqxpS[i+2]` at i=xmax-1 on
    the last row of the last variable plane): pre-existing upstream
    behavior (identical in the SYCL original), read-only, harmless on
    CPU; keep in mind for the GPU phase.
  - ~245k "conditional jump depends on uninitialised value" reports:
    the tile work arrays are allocated and never zeroed (the memset is
    behind `#if 0` in the original SoaDevice.cpp — deliberately disabled
    upstream); ghost cells of work arrays are read before being written.
    Results are identical between both code paths nevertheless.

### Environment notes (ccc)

- Kokkos 4.1.0 via module; installs under
  `/ccc/products/kokkos-4.1.0/gcc--8.3.0__openmpi--4.0.1/{omp,cuda,a100,v100,...}`.
  The module flavor swap is awkward (kokkos-kernels flavor conflict
  unloads kokkos); for the CPU build it is enough to pass
  `KOKKOSHOME=/ccc/products/kokkos-4.1.0/gcc--8.3.0__openmpi--4.0.1/omp`
  to make (also the default in make.kokkos).
- The `omp` flavor has ONLY the OpenMP backend (Serial is not enabled);
  thread count via OMP_NUM_THREADS.

### Status / open items

- Port builds clean and is validated on CPU (OpenMP backend): both the
  default tile-parallel and the `stepbystep=1` kernel variants produce
  identical results. All temporary debug instrumentation has been
  removed from the sources.
- Next: multi-rank MPI run, then the GPU phase.
- GPU phase caveat: ccc Kokkos builds have
  KOKKOS_ENABLE_CUDA_RELOCATABLE_DEVICE_CODE disabled, so the Tile device
  methods defined in Tile.cpp cannot be called from kernels in other TUs;
  they must move to Tile.hpp (or an RDC-enabled Kokkos build is needed)
  before the CUDA backend can link. Documented in HydroC/Kokkos/README.
- Pitfall reminder: any new min/max helper in this port must use the
  if/return + arithmetic-decltype form (see KokkosHelpers.hpp) — the
  ternary form is miscompiled by ccc g++ 8.3.0 at -O3.


## 2026-12-16 — HydroSyclMPI: compile check with oneAPI 2026 (icx 26.0.0)

icx 26.0.0 (icpx/dpcpp) is now available on the login node. Build recipe:
`module unload mpi/openmpi/4.1.7 && module load mpi/intelmpi/26.0.0` (the
intelmpi module conflicts with the default openmpi and provides the
mpiicpc wrapper that make.dpcpp wants), then `make -j 8` in
HydroC/HydroSyclMPI.

- One fix required: oneAPI 2026 enforces the SYCL 2020 rule that
  `sycl::abs` is integer-only — the 8 `sycl::abs(real_t)` calls in
  Tile.cpp are now `sycl::fabs` (same mapping as Kokkos::fabs in the
  Kokkos port). With that the port builds clean; the only remaining
  noise is the `CL/sycl.hpp is deprecated, use sycl/sycl.hpp` warning.
- This also build-verifies the stale-view compute_dt fix in this port
  (commit "Correct stale tile views in compute_dt (HydroSyclMPI)").
- No run possible on the login node: `default_selector_v` finds no
  device (only nvidia.icd in /etc/OpenCL/vendors, no OpenCL CPU
  runtime; ONEAPI_DEVICE_SELECTOR=opencl:cpu fails too). A validation
  run needs a GPU node.
