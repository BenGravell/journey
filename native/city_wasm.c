#include "legendre.h"
static int ids[MAX_PATH];
static Frenet continuous;
static double motion_frame[FR_FRAME], points[102];
static int active;
__attribute__((export_name("data"))) double *data(void) { return graph; }
__attribute__((export_name("ids"))) int *path_ids(void) { return ids; }
__attribute__((export_name("itinerary"))) int custom(int n, unsigned seed,
                                                     int horizon, int van) {
  active = itinerary(&continuous.trip, ids, n, horizon, van);
  continuous.apply = scalar;
  continuous.stall_cost = FR_STALL_COST;
  if (active) fr_begin(&continuous, seed);
  return active;
}
__attribute__((export_name("samples"))) double *samples(void) {
  for (int i = 0; i <= 50; i++) {
    points[2 * i] = longitudinal(&continuous.plan, i / 10.).p;
    points[2 * i + 1] = sample_axis(&continuous.plan.d, i / 10.).p;
  }
  return points;
}
__attribute__((export_name("fr_reset"))) int reset_motion(int id,
                                                          unsigned seed) {
  active = 0;
  if (id < 0 || id >= EDGES) return 0;
  continuous.apply = scalar;
  continuous.stall_cost = FR_STALL_COST;
  fr_depart(&continuous, id, seed);
  active = 1;
  return continuous.trip.n;
}
__attribute__((export_name("fr_step"))) double *step_motion(float a, float b,
                                                            float c, float d,
                                                            float e, float f,
                                                            float g, float h,
                                                            float i, float j) {
  float actions[] = {a, b, c, d, e, f, g, h, i, j};
  if (!active || continuous.trip.reason) return 0;
  for (int k = 0; k < FR_ACTIONS; k++)
    if (!__builtin_isfinite(actions[k])) return 0;
  execute(&continuous, actions);
  fr_trace(&continuous, motion_frame);
  return motion_frame;
}

// Freestanding builds can lower the Motion struct assignment to memcpy.
void *memcpy(void *dst, const void *src, __SIZE_TYPE__ n) {
  volatile unsigned char *p = dst;
  const unsigned char *q = src;
  for (__SIZE_TYPE__ i = 0; i < n; i++) p[i] = q[i];
  return dst;
}

void *memset(void *dst, int value, __SIZE_TYPE__ n) {
  volatile unsigned char *p = dst;
  for (__SIZE_TYPE__ i = 0; i < n; i++) p[i] = value;
  return dst;
}
