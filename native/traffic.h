#pragma once
#ifdef __wasm__
#define fabs __builtin_fabs
#define fmax __builtin_fmax
#else
#include <math.h>
#endif
enum { CARS = 8 };
typedef struct {
  double x[CARS], speed[CARS], goal[CARS], lane[CARS];
  int direction[CARS];
} Cars;
// Evaluate all eight IDM accelerations together. The leader search and
// bumper constraint on either side deliberately keep actor identity/order.
typedef struct {
  double gap[CARS], closing[CARS], acceleration[CARS];
} Interaction;
typedef void (*Accelerate)(const Cars *, Interaction *);

static inline double idm(double speed, double goal, double gap,
                         double closing) {
  double ratio = speed / goal;
  double sq = ratio * ratio;
  double demand = speed * 1.5 + speed * closing / (2 * 1.7320508075688772);
  double desired = (2 + (demand > 0 ? demand : 0)) / gap;
  double a = 1.5 * (1 - sq * sq - desired * desired);
  return a < -12 ? -12 : a;
}

#define ACCELERATE(name, attr, pragma)                                   \
  attr static void name(const Cars *cars, Interaction *interaction) {    \
    pragma for (int i = 0; i < CARS; i++) interaction->acceleration[i] = \
        idm(cars->speed[i], cars->goal[i], interaction->gap[i],          \
            interaction->closing[i]);                                    \
  }
#if defined(__GNUC__) && !defined(__clang__) && \
    (defined(__x86_64__) || defined(__i386__))
#define SIMD_X86 1
ACCELERATE(scalar, __attribute__((optimize("no-tree-vectorize"))), )
ACCELERATE(avx2, __attribute__((target("avx2,prefer-vector-width=256"))),
           _Pragma("omp simd simdlen(4)"))
ACCELERATE(avx512, __attribute__((target("avx512f,prefer-vector-width=512"))),
           _Pragma("omp simd simdlen(8)"))
#else
ACCELERATE(scalar, , )
#endif

static inline Accelerate dispatch(int mode) {
#ifdef SIMD_X86
  if ((mode == 0 || mode == 512) && __builtin_cpu_supports("avx512f"))
    return avx512;
  if ((mode == 0 || mode == 2) && __builtin_cpu_supports("avx2")) return avx2;
#endif
  return (mode == 0 || mode == 1) ? scalar : 0;
}
