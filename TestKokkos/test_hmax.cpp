#include "KokkosHelpers.hpp"
#include <cstdio>
int main() {
    volatile double two = 2.0, three = 3.0;
    printf("hmax(2.0,3.0)=%g hmin(3.0,2.0)=%g\n", (double)hmax(2.0, 3.0), (double)hmin(3.0, 2.0));
    printf("vol hmax(two,three)=%g hmin(three,two)=%g\n", (double)hmax(two, three), (double)hmin(three, two));
    printf("int hmax(2,3)=%d hmin(3,2)=%d\n", (int)hmax(2, 3), (int)hmin(3, 2));
    return 0;
}
