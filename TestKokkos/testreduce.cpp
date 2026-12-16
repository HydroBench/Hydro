#include <Kokkos_Core.hpp>
#include <cstdio>
#include <cfloat>
int main(int argc, char* argv[]) {
    Kokkos::initialize(argc, argv);
    {
        double result = -12345.0;
        Kokkos::parallel_reduce(
            10, KOKKOS_LAMBDA(const int i, double& res) {
                double v = 100.0 + i;
                res = (res < v) ? res : v;
            },
            Kokkos::Min<double>(result));
        printf("Min reducer  : %.17g (expect 100)\n", result);

        double result2 = -12345.0;
        Kokkos::parallel_reduce(
            10, KOKKOS_LAMBDA(const int i, double& res) {
                res += 100.0 + i;
            },
            Kokkos::Sum<double>(result2));
        printf("Sum reducer  : %.17g (expect 1045)\n", result2);

        double result3 = -12345.0;
        Kokkos::parallel_reduce(
            10, KOKKOS_LAMBDA(const int i, double& res) {
                res += 100.0 + i;
            },
            result3);
        printf("plain ref    : %.17g (expect 1045)\n", result3);

        double result4 = -12345.0;
        Kokkos::parallel_reduce(
            "lbl", Kokkos::RangePolicy<>(0, 10),
            KOKKOS_LAMBDA(const int i, double& res) {
                double v = 100.0 + i;
                res = (res < v) ? res : v;
            },
            Kokkos::Min<double>(result4));
        printf("Min+policy   : %.17g (expect 100)\n", result4);

        double result5 = DBL_MAX;
        Kokkos::parallel_reduce(
            10, KOKKOS_LAMBDA(const int i, double& res) {
                double v = 100.0 + i;
                res = (res < v) ? res : v;
            },
            Kokkos::Min<double>(result5));
        printf("Min preinit  : %.17g (expect 100)\n", result5);

        double result6 = -12345.0;
        Kokkos::parallel_reduce(
            10, KOKKOS_LAMBDA(const int i, double& res) {
                double v = 100.0 + i;
                if (v > res) res = v;
            },
            Kokkos::Max<double>(result6));
        printf("Max reducer  : %.17g (expect 109)\n", result6);
    }
    Kokkos::finalize();
    return 0;
}
