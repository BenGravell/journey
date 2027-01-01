#pragma once
#ifdef __wasm__
extern double sin(double), cos(double), atan2(double, double), exp(double);
#define fabs __builtin_fabs
#define sqrt __builtin_sqrt
#define fmax __builtin_fmax
#else
#include <math.h>
#endif

#include "scenario.h"

// Fixed test envelope: Stockholm leg 0, seed 23, 50 ticks, lane centre.
// Maximum travel is 122.5 m. No lane changes, stops or changes of speed limit.
enum { J_TICKS = 50, J_OBS = 5, J_ACTIONS = 6 };
static const double accel[J_ACTIONS] = {-3, -1, 0, 1, 2, 3};
typedef struct {
  double x, y, heading, speed, station, q, d;
  int tick, collision;
} Drive;

typedef struct {
  double x, y, c, s, length, turn;
} Frame;

static inline Drive j_start(void) {
  return (Drive){start_pose[0],
                 start_pose[1],
                 start_pose[2],
                 start_pose[3],
                 0,
                 0,
                 0,
                 0,
                 0};
}

// Each referenceLine segment is cubic. Reconstruct it from endpoint positions
// and derivatives so the JS smoothing and map preprocessing remain
// authoritative.
static inline Frame j_line(double q) {
  int i = (int)q;
  double t = q - i;
  const double *a = knots[i], *b = knots[i + 1];
  double p[2], v[2], dv[2];
  for (int k = 0; k < 2; k++) {
    double delta = b[k] - a[k];
    double u = 3 * delta - 2 * a[k + 2] - b[k + 2];
    double w = a[k + 2] + b[k + 2] - 2 * delta;
    p[k] = a[k] + t * (a[k + 2] + t * (u + t * w));
    v[k] = a[k + 2] + t * (2 * u + 3 * t * w);
    dv[k] = 2 * u + 6 * t * w;
  }
  double length = sqrt(v[0] * v[0] + v[1] * v[1]);
  return (Frame){
      p[0],          p[1],   v[0] / length,
      v[1] / length, length, (v[0] * dv[1] - v[1] * dv[0]) / (length * length)};
}

// Project the rear axle back onto the original, unsmoothed road for progress.
static inline double j_station(const Drive *d) {
  double q = d->q;
  for (int k = 0; k < 5; k++) {
    int i = (int)q;
    double t = q - i;
    const double *a = knots[i] + 4, *b = knots[i + 1] + 4;
    double dx = d->x - a[0] - t * (b[0] - a[0]),
           dy = d->y - a[1] - t * (b[1] - a[1]);
    double du = b[2] - a[2], dv = b[3] - a[3];
    double c = a[2] + t * du, s = a[3] + t * dv;
    double scale = (b[0] - a[0]) * c + (b[1] - a[1]) * s - dx * du - dy * dv;
    double step = (dx * c + dy * s) / fmax(0.25, scale);
    if (fabs(step) < 1e-6) break;
    q += step;
  }
  return q;
}

static inline int j_overlap(const Drive *d, const double *b) {
  double c = cos(d->heading), s = sin(d->heading), u = cos(b[2]), v = sin(b[2]);
  double x = b[0] - d->x + center_offset * (u - c),
         y = b[1] - d->y + center_offset * (v - s);
  double p = 1 + fabs(c * u + s * v), r = fabs(c * v - s * u);
  double l = (vehicle_length * p + vehicle_width * r) / 2 - 1e-10;
  double w = (vehicle_width * p + vehicle_length * r) / 2 - 1e-10;
  return fabs(x * c + y * s) < l && fabs(y * c - x * s) < w &&
         fabs(x * u + y * v) < l && fabs(y * u - x * v) < w;
}

static inline void j_observe(const Drive *d, float *obs) {
  const double *lead = lead_car[d->tick];
  obs[0] = d->speed / 35;
  obs[1] = d->station / 125;
  obs[2] = ((lead[0] - d->x) * cos(d->heading) +
            (lead[1] - d->y) * sin(d->heading)) /
           100;
  obs[3] = lead[3] / 35;
  obs[4] = d->tick / (double)J_TICKS;
}

static inline double j_move(Drive *d, double a, double target, double *lat) {
  // First interval of constantAccelerationCurve, retaining Frenet coordinates.
  double travel = 0.1 * (d->speed + 0.05 * a);
  double length = fmax(5, 1.5 * d->speed);
  Frame f = j_line(d->q);
  double yaw = d->heading - atan2(f.s, f.c),
         correction = (target - d->d) / length - yaw;
  double mid_q = d->q + 0.5 * travel * cos(yaw) / (f.length - d->d * f.turn);
  double mid_d = d->d + 0.5 * travel * sin(yaw);
  Frame mid = j_line(mid_q);
  double t = travel / length;
  double error = (yaw + correction * t / 2) * exp(-t / 2);
  d->q += travel * cos(error) / (mid.length - mid_d * mid.turn);
  d->d += travel * sin(error);
  Frame end = j_line(d->q);
  d->x = end.x - d->d * end.s;
  d->y = end.y + d->d * end.c;
  double heading = atan2(end.s, end.c) + (yaw + correction * t) * exp(-t);
  double lateral = (d->speed + 0.05 * a) * (heading - d->heading) * 10;
  double previous = d->station;
  d->heading = heading;
  d->speed += 0.1 * a;
  d->station = j_station(d);
  d->tick++;
  *lat = lateral;
  return d->station - previous;
}

static inline double j_step(Drive *d, int index) {
  double lateral, a = accel[index];
  double progress = j_move(d, a, 0, &lateral);
  d->collision = j_overlap(d, lead_car[d->tick]);
  return progress / 2 - 0.1 * fmax(0, d->speed - 20) -
         0.005 * (a * a + lateral * lateral) - 100 * d->collision;
}
