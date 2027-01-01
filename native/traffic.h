#pragma once
#include "drive.h"

enum {
  CARS = 8,
  HORIZON = 60,
  SEEDS = 12,
  TRAIN_SEEDS = 8,
  N_ACTIONS = 10,
  FEATURES = 4 + CARS * 3
};
typedef struct {
  double x[CARS], speed[CARS], goal[CARS], lane[CARS];
} Cars;
typedef struct {
  Drive ego;
  Cars traffic;
  double poses[CARS][4];
  double lateral, terms[4];
  int contacts;
} World;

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

static inline void locate(World *w) {
  Cars *cars = &w->traffic;
  for (int i = 0; i < CARS; i++) {
    int k = (int)cars->x[i];
    double t = cars->x[i] - k, offset = 3.4 + 1.7 * cars->lane[i];
    const double *a = mainline[k], *b = mainline[k + 1];
    double h = a[2] + t * (b[2] - a[2]);
    double *p = w->poses[i];
    p[0] = a[0] + t * (b[0] - a[0]) - offset * sin(h);
    p[1] = a[1] + t * (b[1] - a[1]) + offset * cos(h);
    p[2] = h;
    p[3] = cars->speed[i];
  }
}

static inline void freeway_reset(World *w, int seed_index) {
  w->ego = j_start();
  w->lateral = 0;
  w->contacts = 0;
  const double *row = initial_traffic[seed_index];
  for (int i = 0; i < CARS; i++) {
    w->traffic.x[i] = row[3 * i];
    w->traffic.goal[i] = w->traffic.speed[i] = row[3 * i + 1];
    w->traffic.lane[i] = row[3 * i + 2];
  }
  locate(w);
}

// All traffic is on the through road. Seeds have no scheduled NPC
// lane changes within this horizon. Same-lane order cannot change.
static inline void traffic_step(World *w, Accelerate apply) {
  Cars *cars = &w->traffic;
  Interaction req;
  int leaders[CARS];
  for (int i = 0; i < CARS; i++) {
    int j = i + 1;
    while (j < CARS && cars->lane[i] != cars->lane[j]) j++;
    leaders[i] = j;
    req.gap[i] =
        j == CARS ? 1e100 : fmax(0.1, cars->x[j] - cars->x[i] - vehicle_length);
    req.closing[i] = j == CARS ? 0 : cars->speed[i] - cars->speed[j];
  }
  apply(cars, &req);
  for (int i = CARS - 1; i >= 0; i--) {
    int j = leaders[i];
    double x = cars->x[i], v = cars->speed[i], a = req.acceleration[i];
    double gap = w->ego.station - x;
    if (gap > 0 && fabs(w->lateral - 1.7 * cars->lane[i]) < 1.9) {
      double follow = idm(v, cars->goal[i], fmax(0.1, gap - vehicle_length),
                          v - w->ego.speed);
      if (follow < a) a = follow;
    }
    double speed = fmax(0, v + 0.1 * a);
    double moved = x + 0.05 * (v + speed);
    if (j < CARS && cars->x[j] - moved < 5) {
      moved = fmax(x, cars->x[j] - 5);
      if (cars->speed[j] < speed) speed = cars->speed[j];
    }
    cars->x[i] = moved;
    cars->speed[i] = speed;
  }
  locate(w);
}

static inline double freeway_step(World *w, int index, Accelerate apply) {
  traffic_step(w, apply);
  Drive *d = &w->ego;
  double lat, a = index % 5 - 1;
  double progress = j_move(d, a, index < 5 ? 0 : -3.4, &lat);
  int k = (int)d->station;
  double t = d->station - k;
  const double *u = knots[k], *v = knots[k + 1];
  double c = u[6] + t * (v[6] - u[6]), s = u[7] + t * (v[7] - u[7]);
  w->lateral = ((d->y - u[5] - t * (v[5] - u[5])) * c -
                (d->x - u[4] - t * (v[4] - u[4])) * s) /
                   sqrt(c * c + s * s) -
               3.4;
  w->contacts = 0;
  for (int i = 0; i < CARS; i++)
    if (fabs(w->traffic.x[i] - d->station) < 6 && j_overlap(d, w->poses[i]))
      w->contacts |= 1 << i;
  d->collision = w->contacts != 0;
  w->terms[0] = progress / 2;
  w->terms[1] = -0.1 * fmax(0, d->speed - 20);
  w->terms[2] = -0.005 * (a * a + lat * lat);
  w->terms[3] = -100 * d->collision;
  return w->terms[0] + w->terms[1] + w->terms[2] + w->terms[3];
}

static inline void freeway_observe(const World *w, float *out) {
  const Drive *e = &w->ego;
  *out++ = e->speed / 40;
  *out++ = e->station / 160;
  *out++ = w->lateral / 5;
  *out++ = e->tick / (double)HORIZON;
  double c = cos(e->heading), s = sin(e->heading);
  for (int i = 0; i < CARS; i++) {
    double x = w->poses[i][0] - e->x, y = w->poses[i][1] - e->y;
    *out++ = (x * c + y * s) / 320;
    *out++ = (y * c - x * s) / 64;
    *out++ = w->poses[i][3] / 40;
  }
}
