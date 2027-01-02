#pragma once
#include "legendre.h"

// Each row describes an actor relative to the CURRENT ego station. Predictions
// roll the traffic model forward with the ego holding speed and lateral offset.
static inline void actors(const Trip *w, double anchor, float *out) {
  for (int i = 0; i < CARS; i++) {
    int present = w->cars.x[i] >= 0 && w->cars.x[i] < length_of(w);
    *out++ = present;
    *out++ = present ? clip((w->cars.x[i] - anchor) / 500, -1, 1) : 0;
    *out++ = present ? w->cars.direction[i] * w->cars.speed[i] / 32 : 0;
    *out++ = present ? w->cars.lane[i] / 16 : 0;
  }
}
static inline void fr_observe(Frenet *f, float *out) {
  double begin = f->profiling ? now_seconds() : 0;
  const Trip *w = &f->trip;
  const double *e = road(w, w->k);
  double m = margin_at(w, w->k);
  *out++ = w->speed / 32;
  *out++ = w->lane / fmax(m, 1e-6);
  *out++ = w->accel / 6;
  *out++ = f->lateral_v / 2.5;
  *out++ = f->lateral_a / 3;
  *out++ = w->tick / (double)w->horizon;
  *out++ = clip((length_of(w) - w->station) / 2000, 0, 1);
  *out++ = w->van;
  if (f->profiling)
    f->elapsed[1] += now_seconds() - begin;
  begin = f->profiling ? now_seconds() : 0;
  // First occupied node at each forecast time.
  int offsets[] = {0, 10, 30, 50};
  for (int h = 0; h < 4; h++) {
    double distance = 160;
    for (int k = w->k; k < w->n && w->end[k] - w->station < 160; k++) {
      if (hazard(w, k, w->tick + offsets[h])) {
        distance = w->end[k] - w->station;
        break;
      }
    }
    *out++ = distance / 160;
  }
  if (f->profiling)
    f->elapsed[2] += now_seconds() - begin;
  begin = f->profiling ? now_seconds() : 0;
  double look[] = {0, 10, 25, 50, 100, 160};
  double along = w->station - (w->k ? w->end[w->k - 1] : 0);
  double x = e[X] + along * e[DX] - w->lane * e[DY],
         y = e[Y] + along * e[DY] + w->lane * e[DX];
  for (int i = 0; i < 6; i++) {
    double s = clip(w->station + look[i], 0, length_of(w));
    int k = segment(w, w->k, s);
    const double *r = road(w, k);
    double q = s - (k ? w->end[k - 1] : 0);
    double dx = r[X] + q * r[DX] - x, dy = r[Y] + q * r[DY] - y;
    *out++ = (e[DX] * dx + e[DY] * dy) / 200;
    *out++ = (e[DX] * dy - e[DY] * dx) / 200;
    *out++ = e[DX] * r[DX] + e[DY] * r[DY];
    *out++ = e[DX] * r[DY] - e[DY] * r[DX];
    *out++ = right_limit(w, k) / 16;
    *out++ = left_limit(w, k) / 16;
    *out++ = r[LIMIT] / 32;
    *out++ = r[LANES] / 3;
    *out++ = pavement(w, k) > 0;
    *out++ = (r[CROSS] + 2 * r[JUNCTION]) / 3;
  }
  if (f->profiling)
    f->elapsed[1] += now_seconds() - begin;
  begin = f->profiling ? now_seconds() : 0;
  Trip predicted = *w;
  for (int h = 0, step = 0; h < 4; h++) {
    for (; step < offsets[h]; step++) {
      neighbors(&predicted, f->apply);
      predicted.station =
          clip(predicted.station + .1 * w->speed, 0, length_of(w));
      predicted.tick++;
    }
    actors(&predicted, w->station, out);
    out += 4 * CARS;
  }
  if (f->profiling)
    f->elapsed[2] += now_seconds() - begin;
}
