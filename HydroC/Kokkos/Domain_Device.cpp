//
//
// Some Transfers to and from Device
//

#include "Domain.hpp"

#include "ParallelInfo.hpp"

#include "Tile_Shared_Variables.hpp"

#include "KokkosHelpers.hpp"

#include <cassert>

void Domain::sendUoldToDevice() {

    for (int var = 0; var < NB_VAR; var++) {
        auto matrice = (*m_uold)(var);
        RArray2D<real_t> matDevice(onHost.m_uold(var));

        assert(matrice->getH() == matDevice.getH());
        assert(matrice->getW() == matDevice.getW());

        hydroCopyBytesToDevice(matDevice.data(), matrice->data(),
                               (size_t)matDevice.getH() * matDevice.getW() * sizeof(real_t));
    }
}

void Domain::getUoldFromDevice() {

    for (int var = 0; var < NB_VAR; var++) {

        auto matrice = (*m_uold)(var);
        RArray2D<real_t> matDevice(onHost.m_uold(var));
        int32_t lgr = matrice->getH() * matrice->getW();

        assert(matrice->getH() == matDevice.getH());
        assert(matrice->getW() == matDevice.getW());

        hydroCopyBytesToHost(matrice->data(), matDevice.data(), (size_t)lgr * sizeof(real_t));
    }
}
