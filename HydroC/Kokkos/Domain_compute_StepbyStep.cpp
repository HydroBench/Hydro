/*
 * Domain_compute_StepbyStep.cpp
 *
 *  Created on: 27 avr. 2021
 *      Author: weilljc
 */

#include "Domain.hpp"
#include "ParallelInfo.hpp"
#include "Utilities.hpp"
#include "cclock.hpp"

#include "KokkosHelpers.hpp"


real_t Domain::computeTimeStepByStep(bool doComputeDt) {
    real_t dt = 0, last_dt = zero;

    for (int32_t pass = 0; pass < 2; pass++) {
        double start, startT, endT;

        auto the_tiles = m_tilesOnDevice;
        auto tileSize = m_tileSize + 2 * m_ExtraLayer;

        // The SYCL version launched an nd_range<3> over (tiles, tileSize,
        // tileSize) with a (1, 8, 32) workgroup. The per cell guards inside
        // the tile methods make the exact launch shape irrelevant for
        // correctness so a plain MDRangePolicy is used here. The lambda
        // indices (t, a, b) map positionally to the SYCL global ids
        // (0, 1, 2).
        Kokkos::MDRangePolicy<Kokkos::Rank<3>> ndr_def({0, 0, 0},
                                                       {m_nbTiles, tileSize, tileSize});

#ifdef MPI_ON
        // This is modifying uold
        boundary_init();
        boundary_process();

        start = Custom_Timer::dcclock();
        startT = start;

        sendUoldToDevice(); // Since Uold is modified by the two previous routines
        endT = Custom_Timer::dcclock();
        m_mainTimer.add(SENDUOLD, endT - startT);

        startT = endT;
#else

        start = startT = Custom_Timer::dcclock();
        int32_t b_d = m_boundary_down, b_u = m_boundary_up;
        int32_t b_l = m_boundary_left, b_r = m_boundary_right;

        Kokkos::parallel_for(
            m_nbTiles, KOKKOS_LAMBDA(const int idx) {
                auto &my_tile = the_tiles[idx];
                my_tile.boundary_process(b_l, b_r, b_u, b_d);
            });
        Kokkos::fence();

        endT = Custom_Timer::dcclock();
        m_mainTimer.add(BOUNDEXEC, endT - startT);
        startT = endT;

#endif

        // Update Dt
        auto dt = m_dt, dx = m_dx;
        Kokkos::parallel_for(
            1, KOKKOS_LAMBDA(const int) {
                the_tiles[0].deviceSharedVariables()->m_dt = dt;
                the_tiles[0].deviceSharedVariables()->m_dx = dx;
            });
        Kokkos::fence();

        // do Gather => Validated
        Kokkos::parallel_for(
            ndr_def, KOKKOS_LAMBDA(const int t, const int a, const int b) {
                the_tiles[t].gatherconserv(a, b);
            });

        double start_wait = Custom_Timer::dcclock();
        Kokkos::fence();

        endT = Custom_Timer::dcclock();
        m_mainTimer.add(WAITQUEUE, endT - start_wait);

        m_mainTimer.add(GATHCVAR, endT - startT);

        if (m_prt) {
            std::cout << "= = = = = = = =  = =" << std::endl;
            std::cout << "      Godunov" << std::endl;
            std::cout << "= = = = = = = =  = =" << std::endl;
            std::cout << std::endl << " scan " << (int32_t)m_scan << std::endl;
            std::cout << std::endl << " time " << m_tcur << std::endl;
            std::cout << std::endl << " dt " << m_dt << std::endl;
        }

        startT = endT;

        Kokkos::parallel_for(
            ndr_def, KOKKOS_LAMBDA(const int t, const int a, const int b) {
                the_tiles[t].constprim(a, b);
            });
        start_wait = Custom_Timer::dcclock();
        Kokkos::fence();

        endT = Custom_Timer::dcclock();
        m_mainTimer.add(WAITQUEUE, endT - start_wait);
        m_mainTimer.add(CONSTPRIM, endT - startT);

        startT = endT;

        auto smallp = Square(onHost.m_smallc) / onHost.m_gamma; // TODO: We
        Kokkos::parallel_for(
            ndr_def, KOKKOS_LAMBDA(const int t, const int a, const int b) {
                the_tiles[t].eos(TILE_FULL, a, b, smallp);
            });

        start_wait = Custom_Timer::dcclock();
        Kokkos::fence();

        endT = Custom_Timer::dcclock();
        m_mainTimer.add(WAITQUEUE, endT - start_wait);
        m_mainTimer.add(EOS, endT - startT);

        if (m_iorder > 1) {
            startT = endT;
            real_t ov_slope_type = one / onHost.m_slope_type;

            Kokkos::parallel_for(
                ndr_def, KOKKOS_LAMBDA(const int t, const int a, const int b) {
                    the_tiles[t].slope(a, b, ov_slope_type);
                });

            start_wait = Custom_Timer::dcclock();
            Kokkos::fence();
            endT = Custom_Timer::dcclock();
            m_mainTimer.add(WAITQUEUE, endT - start_wait);
            m_mainTimer.add(SLOPE, endT - startT);
            // Slope must be finished before trace
        }

        startT = endT;
        real_t zerol = zero, zeror = zero, project = zero;
        real_t dtdx = m_dt / m_dx;
        if (onHost.m_scheme == SCHEME_MUSCL) { // MUSCL-Hancock method
            zerol = -hundred / dtdx;
            zeror = hundred / dtdx;
            project = one;
        }

        if (onHost.m_scheme == SCHEME_PLMDE) { // standard PLMDE
            zerol = zero;
            zeror = zero;
            project = one;
        }

        if (onHost.m_scheme == SCHEME_COLLELA) { // Collela's method
            zerol = zero;
            zeror = zero;
            project = zero;
        }

        Kokkos::parallel_for(
            ndr_def, KOKKOS_LAMBDA(const int t, const int a, const int b) {
                the_tiles[t].trace(a, b, zerol, zeror, project, dtdx);
            });

        start_wait = Custom_Timer::dcclock();
        Kokkos::fence(); // Trace must be finished before qleftr

        endT = Custom_Timer::dcclock();
        m_mainTimer.add(WAITQUEUE, endT - start_wait);

        m_mainTimer.add(TRACE, endT - startT);

        startT = endT;
        Kokkos::parallel_for(
            ndr_def, KOKKOS_LAMBDA(const int t, const int a, const int b) {
                the_tiles[t].qleftright(a, b);
            });

        Kokkos::fence();
        start_wait = Custom_Timer::dcclock();
        Kokkos::fence();

        endT = Custom_Timer::dcclock();

        m_mainTimer.add(WAITQUEUE, endT - start_wait);

        double qleftTime = endT - startT;

        m_mainTimer.add(QLEFTR, qleftTime);

        startT = endT;
        real_t gamma6 = (onHost.m_gamma + one) / (two * onHost.m_gamma);
        real_t smallpp = onHost.m_smallr * smallp;

        Kokkos::parallel_for(
            ndr_def, KOKKOS_LAMBDA(const int t, const int a, const int b) {
                the_tiles[t].riemann(a, b, smallp, gamma6, smallpp);
            });
        start_wait = Custom_Timer::dcclock();
        Kokkos::fence();
        endT = Custom_Timer::dcclock();
        m_mainTimer.add(WAITQUEUE, endT - start_wait);

        m_mainTimer.add(RIEMANN, endT - startT);

        startT = endT;
        Kokkos::parallel_for(
            ndr_def, KOKKOS_LAMBDA(const int t, const int a, const int b) {
                the_tiles[t].compflx(a, b);
            });
        start_wait = Custom_Timer::dcclock();
        Kokkos::fence();

        endT = Custom_Timer::dcclock();
        m_mainTimer.add(WAITQUEUE, endT - start_wait);

        m_mainTimer.add(COMPFLX, endT - startT);

        // we have to wait here that all tiles are ready to update uold
        startT = endT;

        Kokkos::parallel_for(
            ndr_def, KOKKOS_LAMBDA(const int t, const int a, const int b) {
                the_tiles[t].updateconserv(a, b, dtdx);
            });

        start_wait = Custom_Timer::dcclock();
        Kokkos::fence();
        endT = Custom_Timer::dcclock();
        m_mainTimer.add(WAITQUEUE, endT - start_wait);

        m_mainTimer.add(UPDCVAR, endT - startT);

        startT = endT;

        if (doComputeDt && pass != 0) {

            if (m_scan == Y_SCAN) {
                Kokkos::parallel_for(
                    m_nbTiles, KOKKOS_LAMBDA(const int t) {
                        the_tiles[t].swapScan();
                        the_tiles[t].swapStorageDims();
                    });
                Kokkos::fence();
            }

            Kokkos::parallel_for(
                ndr_def, KOKKOS_LAMBDA(const int t, const int a, const int b) {
                    the_tiles[t].computeDt1(a, b);
                });
            Kokkos::fence();

            Kokkos::parallel_for(
                ndr_def, KOKKOS_LAMBDA(const int t, const int a, const int b) {
                    the_tiles[t].eos(TILE_INTERIOR, a, b, smallp);
                });
            Kokkos::fence();

            real_t courno;
            Kokkos::parallel_reduce(
                ndr_def,
                KOKKOS_LAMBDA(const int t, const int a, const int b, real_t &res) {
                    real_t courn = the_tiles[t].computeDt2(a, b);
                    res = hmax(res, courn);
                },
                Kokkos::Max<real_t>(courno));

            start_wait = Custom_Timer::dcclock();
            Kokkos::fence();

            endT = Custom_Timer::dcclock();
            m_mainTimer.add(WAITQUEUE, endT - start_wait);

            endT = Custom_Timer::dcclock();
            m_mainTimer.add(COMPDT, endT - startT);

            if (m_scan == Y_SCAN) {
                Kokkos::parallel_for(
                    m_nbTiles, KOKKOS_LAMBDA(const int t) {
                        the_tiles[t].swapScan();
                        the_tiles[t].swapStorageDims();
                    });
                Kokkos::fence();
            }

            last_dt = onHost.m_cfl * m_dx / hmax(courno, onHost.m_smallc);

        } else
            last_dt = m_dt; // So no change at all !

        // we have to wait here that uold has been fully updated by all tiles
        double end = Custom_Timer::dcclock();
        m_mainTimer.add(ALLTILECMP, (end - start));

        if (m_prt) {
            std::cout << "After pass " << pass << " direction [" << m_scan << "]" << std::endl;
        }

#ifdef MPI_ON
        startT = Custom_Timer::dcclock();
        getUoldFromDevice();
        m_mainTimer.add(GETUOLD, Custom_Timer::dcclock() - startT);
#endif

        if (pass == 0)
            changeDirection();

    } // X_SCAN - Y_SCAN

    // final estimation of the time step
    dt = last_dt;
    // inquire the other MPI domains
    dt = reduceMin(dt);

    return dt;
}
