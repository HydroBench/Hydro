//
// Implementation of Array of 2D arrays on devices
//

#include "SoaDevice.hpp"

// #define ALIGNEXT 128

inline void adjust(int32_t &_w, int32_t &_h, int32_t size) {
#ifdef ALIGNEXT
    int nb_elt_per_align = ALIGNEXT / size;
    int remain = _w % nb_elt_per_align;
    if (remain)
        _w += (nb_elt_per_align - remain);
    remain = _h % nb_elt_per_align;
    if (remain)
        _h += (nb_elt_per_align - remain);
#endif
}

template <typename T>
SoaDevice<T>::SoaDevice(int variables, int32_t w, int32_t h)
    : m_w(w), m_h(h), m_nbvariables(variables) {
    adjust(m_w, m_h, sizeof(T));
    m_2Dsize = m_w * m_h;
    m_array = (T *)Kokkos::kokkos_malloc("SoaDevice",
                                         (size_t)m_2Dsize * m_nbvariables * sizeof(T));
    m_managed = true;
    m_swapped = false;
}

template <typename T> SoaDevice<T>::~SoaDevice() {

    if (m_array != nullptr && m_managed) {
        Kokkos::kokkos_free(m_array);
        m_array = nullptr;
    }
}

template <typename T>
Array2D<T>::Array2D(int32_t w, int32_t h) : m_w(w), m_h(h), m_managed_alloc(true) {
    adjust(m_w, m_h, sizeof(T));

    m_data = (T *)Kokkos::kokkos_malloc("Array2D", (size_t)m_w * m_h * sizeof(T));
    m_swapped = false;
}

template <typename T> Array2D<T>::~Array2D() {

    if (m_data != nullptr && m_managed_alloc) {
        Kokkos::kokkos_free(m_data);
        m_data = nullptr;
    }
}

template <typename T>
Array1D<T>::Array1D(int32_t lgr) {
    m_data = (T *)Kokkos::kokkos_malloc("Array1D", (size_t)lgr * sizeof(T));
    m_lgr = lgr;
}

template <typename T> Array1D<T>::~Array1D() {

    if (m_data != nullptr) {
        Kokkos::kokkos_free(m_data);
        m_data = nullptr;
    }
}

template <>
void RArray2D<real_t>::putFullCol(int32_t x, int32_t offy, real_t *theCol, int32_t lgr) {
    for (int32_t j = 0; j < lgr; j++) {
        m_data[(j + offy) * m_w + x] = theCol[j];
    }
}

template class Array1D<real_t>;
template class Array2D<real_t>;
template class SoaDevice<real_t>;
