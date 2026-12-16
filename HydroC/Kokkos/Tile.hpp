//
// (C) Guillaume.Colin-de-Verdiere at CEA.Fr
//
#ifndef TILE_H
#define TILE_H
//

#include "EnumDefs.hpp"
#include "SoaDevice.hpp"
#include "Tile_Shared_Variables.hpp"
#include "precision.hpp"

#include <cstdint>

class DeviceBuffers;
struct TilesSharedVariables;

class Tile {

  private:
    int32_t m_hasBeenProcessed;

    // dimensions
    int32_t m_nx, m_ny;     // internal box size
    int32_t m_offx, m_offy; // offset of the tile in the domain
    int32_t m_gnx, m_gny;   // total domain size
    int32_t m_extraLayer;

    // Godunov variables and arrays
    godunovDir_t m_scan;

    // work arrays private to a tile
    SoaDevice<real_t> m_u;    // NXT, NYT
    SoaDevice<real_t> m_flux; // NX + 1, NY + 1

    SoaDevice<real_t> m_q, m_qxm, m_qxp, m_dq;    // NXT, NYT
    SoaDevice<real_t> m_qleft, m_qright, m_qgdnv; // NX + 1, NY + 1
    Array2D<real_t> m_c, m_e;                     // NXT, NYT

    // work arrays for a single row/column
    Array1D<real_t> m_sgnm; //
    Array1D<real_t> m_pl;

    // Shared variables for all tiles

    TilesSharedVariables *m_onDevice;

    bool m_swapped;
    // Some internal arrays access routines

    KOKKOS_FUNCTION
    SoaDevice<real_t> &getQ() { return m_q; }

    KOKKOS_FUNCTION
    SoaDevice<real_t> &getQXM() { return m_qxm; }
    KOKKOS_FUNCTION
    SoaDevice<real_t> &getQXP() { return m_qxp; }

    KOKKOS_FUNCTION
    SoaDevice<real_t> &getDQ() { return m_dq; }
    KOKKOS_FUNCTION
    SoaDevice<real_t> &getQLEFT() { return m_qleft; }
    KOKKOS_FUNCTION
    SoaDevice<real_t> &getQRIGHT() { return m_qright; }
    KOKKOS_FUNCTION
    SoaDevice<real_t> &getQGDNV() { return m_qgdnv; }
    KOKKOS_FUNCTION
    Array2D<real_t> &getC() { return m_c; }
    KOKKOS_FUNCTION
    Array2D<real_t> &getE() { return m_e; }

    KOKKOS_FUNCTION
    real_t *getSGNM() { return m_sgnm.data(); }
    KOKKOS_FUNCTION
    real_t *getPL() { return m_pl.data(); }

    // compute routines
    KOKKOS_FUNCTION
    void slopeOnRow(int32_t xmin, int32_t xmax, Preal_t qS, Preal_t dqS, real_t ov_slope_type);

    KOKKOS_FUNCTION
    void traceonRow(int32_t xmin, int32_t xmax, real_t dtdx, real_t zeror, real_t zerol,
                    real_t project, Preal_t cS, Preal_t qIDS, Preal_t qIUS, Preal_t qIVS,
                    Preal_t qIPS, Preal_t dqIDS, Preal_t dqIUS, Preal_t dqIVS, Preal_t dqIPS,
                    Preal_t pqxpIDS, Preal_t pqxpIUS, Preal_t pqxpIVS, Preal_t pqxpIPS,
                    Preal_t pqxmIDS, Preal_t pqxmIUS, Preal_t pqxmIVS, Preal_t pqxmIPS);
    KOKKOS_FUNCTION
    void qleftrOnRow(int32_t xmin, int32_t xmax, Preal_t pqleftS, Preal_t pqrightS, Preal_t pqxmS,
                     Preal_t pqxpS);
    KOKKOS_FUNCTION
    void compflxOnRow(int32_t xmin, int32_t xmax, real_t entho, Preal_t qgdnvIDS, Preal_t qgdnvIUS,
                      Preal_t qgdnvIVS, Preal_t qgdnvIPS, Preal_t fluxIVS, Preal_t fluxIUS,
                      Preal_t fluxIPS, Preal_t fluxIDS);
    KOKKOS_FUNCTION
    void eosOnRow(int32_t xmin, int32_t xmax, real_t smallp, Preal_t qIDS, Preal_t eS, Preal_t qIPS,
                  Preal_t cS);
    KOKKOS_FUNCTION
    void constprimOnRow(int32_t xmin, int32_t xmax, Preal_t qIDS, Preal_t qIPS, Preal_t qIVS,
                        Preal_t qIUS, Preal_t uIDS, Preal_t uIPS, Preal_t uIVS, Preal_t uIUS,
                        Preal_t eS);
    KOKKOS_FUNCTION
    void riemannOnRow(int32_t xmin, int32_t xmax, real_t smallp, real_t gamma6, real_t smallpp,
                      Preal_t qgdnvIDS, Preal_t qgdnvIUS, Preal_t qgdnvIPS, Preal_t qgdnvIVS,
                      Preal_t qleftIDS, Preal_t qleftIUS, Preal_t qleftIPS, Preal_t qleftIVS,
                      Preal_t qrightIDS, Preal_t qrightIUS, Preal_t qrightIPS, Preal_t qrightIVS,
                      long *__restrict__ goon, Preal_t sgnm, Preal_t pstar, Preal_t rl, Preal_t ul,
                      Preal_t pl, Preal_t rr, Preal_t ur, Preal_t pr, Preal_t cl, Preal_t cr);

    KOKKOS_FUNCTION
    void riemannOnRowInRegs(int32_t xmin, int32_t xmax, real_t smallp, real_t gamma6,
                            real_t smallpp, Preal_t qgdnvIDS, Preal_t qgdnvIUS, Preal_t qgdnvIPS,
                            Preal_t qgdnvIVS, Preal_t qleftIDS, Preal_t qleftIUS, Preal_t qleftIPS,
                            Preal_t qleftIVS, Preal_t qrightIDS, Preal_t qrightIUS,
                            Preal_t qrightIPS, Preal_t qrightIVS, Preal_t sgnm);
    KOKKOS_FUNCTION
    void compute_dt_loop2OnRow(real_t &tmp1, real_t &tmp2, int32_t xmin, int32_t xmax, Preal_t cS,
                               Preal_t qIUS, Preal_t qIVS);
    KOKKOS_FUNCTION
    void compute_dt_loop1OnRow(int32_t xmin, int32_t xmax, Preal_t qIDS, Preal_t qIPS, Preal_t qIUS,
                               Preal_t qIVS, Preal_t uoldIDS, Preal_t uoldIUS, Preal_t uoldIVS,
                               Preal_t uoldIPS, Preal_t eS);

    KOKKOS_FUNCTION
    void updateconserv1Row(int32_t xmin, int32_t xmax, real_t dtdx, Preal_t uIDS, Preal_t uIUS,
                           Preal_t uIVS, Preal_t uIPS, Preal_t uoldIDS, Preal_t uoldIUS,
                           Preal_t uoldIVS, Preal_t uoldIPS, Preal_t fluxIDS, Preal_t fluxIVS,
                           Preal_t fluxIUS, Preal_t fluxIPS);
    KOKKOS_FUNCTION
    real_t compute_dt();
    KOKKOS_FUNCTION
    void gatherconservXscan(int32_t xmin, int32_t xmax, Preal_t uIDS, Preal_t uIUS, Preal_t uIVS,
                            Preal_t uIPS, Preal_t uoldIDS, Preal_t uoldIUS, Preal_t uoldIVS,
                            Preal_t uoldIPS);
    KOKKOS_FUNCTION
    void gatherconservYscan();

    KOKKOS_FUNCTION
    void updateconservXscan(int32_t xmin, int32_t xmax, Preal_t uIDS, Preal_t uIUS, Preal_t uIVS,
                            Preal_t uIPS, Preal_t uoldIDS, Preal_t uoldIUS, Preal_t uoldIVS,
                            Preal_t uoldIPS);
    KOKKOS_FUNCTION
    void updateconservYscan(int32_t s, int32_t xmin, int32_t xmax, Preal_t uoldIDS, Preal_t uoldIPS,
                            Preal_t uoldIVS, Preal_t uoldIUS, RArray2D<real_t> &uID,
                            RArray2D<real_t> &uIP, RArray2D<real_t> &uIV, RArray2D<real_t> &uIU,
                            Preal_t pl);

    KOKKOS_FUNCTION
    void getExtends(tileSpan_t span, int32_t &xmin, int32_t &xmax, int32_t &ymin, int32_t &ymax) {
        // returns the dimension of the tile with or without ghost cells.
        if (span == TILE_INTERIOR) {
            xmin = m_extraLayer;
            xmax = m_extraLayer + m_nx;
            ymin = m_extraLayer;
            ymax = m_extraLayer + m_ny;
        } else { // TILE_FULL
            xmin = 0;
            xmax = 2 * m_extraLayer + m_nx;
            ymin = 0;
            ymax = 2 * m_extraLayer + m_ny;
        }

        if (m_scan == Y_SCAN) {
            int t = xmin;
            xmin = ymin;
            ymin = t;
            t = xmax;
            xmax = ymax;
            ymax = t;
        }
    };

  protected:
  public:
    // basic constructor
    Tile(void); // default constructor

    // destructor
    ~Tile();

    void initTile();
    bool isSwapped() const { return m_swapped; }

    void setShared(TilesSharedVariables *ptr) { m_onDevice = ptr; }

    KOKKOS_FUNCTION
    void initCandE();

    KOKKOS_FUNCTION
    TilesSharedVariables *deviceSharedVariables() { return m_onDevice; }

    KOKKOS_FUNCTION
    void swapScan() {
        if (m_scan == X_SCAN)
            m_scan = Y_SCAN;
        else
            m_scan = X_SCAN;
    }

    KOKKOS_FUNCTION
    godunovDir_t godunovDir() const { return m_scan; }

    KOKKOS_FUNCTION
    void swapStorageDims();

    KOKKOS_FUNCTION
    void boundary_process(int32_t, int32_t, int32_t, int32_t);

    KOKKOS_FUNCTION
    void slope();

    KOKKOS_FUNCTION
    void slope(int32_t y, int32_t x, real_t ov_slope_type);

    KOKKOS_FUNCTION
    void eos(tileSpan_t span);

    KOKKOS_FUNCTION
    void eos(tileSpan_t span, int32_t y, int32_t x, real_t smallp);

    KOKKOS_FUNCTION
    void godunov();

    KOKKOS_FUNCTION
    void riemann();

    KOKKOS_FUNCTION
    void riemann(int32_t row, int32_t col, real_t smallp, real_t gamma6, real_t smallpp);

    KOKKOS_FUNCTION
    void compflx();

    KOKKOS_FUNCTION
    void compflx(int32_t y, int32_t x);

    KOKKOS_FUNCTION
    void trace();

    KOKKOS_FUNCTION
    void trace(int32_t row, int32_t col, real_t zerol, real_t zeror, real_t project, real_t dtdx);

    KOKKOS_FUNCTION
    void qleftright();

    KOKKOS_FUNCTION
    void qleftright(int32_t y, int32_t x);

    KOKKOS_FUNCTION
    void gatherconserv();

    KOKKOS_FUNCTION
    void gatherconserv(int32_t d, int32_t d2);

    KOKKOS_FUNCTION
    void updateconserv();

    KOKKOS_FUNCTION
    void updateconserv1();

    KOKKOS_FUNCTION
    void updateconserv(int32_t y, int32_t x, real_t dtdx);

    KOKKOS_FUNCTION
    void updateconserv1(int32_t d, int32_t x, real_t dtdx);

    KOKKOS_FUNCTION
    real_t computeDt(); // returns local time step

    KOKKOS_FUNCTION
    void computeDt1(int32_t, int32_t);

    KOKKOS_FUNCTION
    real_t computeDt2(int32_t, int32_t);

    KOKKOS_FUNCTION
    void constprim();

    KOKKOS_FUNCTION
    void constprim(int32_t row, int32_t col);

    void setExtend(int32_t nx, int32_t ny, int32_t gnx, int32_t gny, int32_t offx, int32_t offy,
                   int32_t extra);

    void notProcessed() { m_hasBeenProcessed = 0; }
    void doneProcessed(int step) { m_hasBeenProcessed = step; }
    int32_t isProcessed(int step) { return m_hasBeenProcessed == step; }

    KOKKOS_FUNCTION
    void infos();
};
#endif
// EOF
