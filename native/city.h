#pragma once
#include "graph.h"
#include "traffic.h"

// Read-only after loading. Both native and WASM use the same graph layout.
static double graph[VALUES];
enum {
  X,
  Y,
  DX,
  DY,
  LENGTH,
  LIMIT,
  LANES,
  CROSS,
  JUNCTION,
  FIRST,
  COUNT,
  FROM,
  TO,
  SECTOR
};
enum { MAX_PATH = 2048, CITY_TICKS = 600, CITY_TRACE = 40 };
static inline const double *edge_at(int id) { return graph + id * STRIDE; }
static inline unsigned mix(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  return x ^ (x >> 16);
}
typedef struct {
  int horizon, van;
  int path[MAX_PATH], n, k, tick, reason, invalid, contact;
  unsigned seed;
  double end[MAX_PATH], station, speed, lane, accel;
  Cars cars;
  int cursor[CARS];
} Trip;

static inline int reserved(int id) {
  for (int i = 0; i < 8; i++)
    if (held[i] == id) return 1;
  return 0;
}
static inline int route(Trip *w, int id, unsigned seed) {
  w->horizon = CITY_TICKS;
  w->van = 0;
  w->n = 0;
  double end = 0;
  while (w->n < MAX_PATH) {
    const double *e = edge_at(id);
    w->path[w->n] = id;
    end += e[LENGTH];
    w->end[w->n++] = end;
    if (end >= 650 || !e[COUNT]) break;
    int start = mix(seed + w->n) % (int)e[COUNT];
    int next = -1;
    for (int j = 0; j < (int)e[COUNT]; j++) {
      int candidate = (int)
          graph[EDGES * STRIDE + (int)e[FIRST] + (start + j) % (int)e[COUNT]];
      int repeated = 0;
      for (int h = 0; h < w->n; h++)
        if (w->path[h] == candidate) repeated = 1;
      if (!repeated) {
        next = candidate;
        break;
      }
    }
    if (next < 0) break;
    id = next;
  }
  return end >= 200;
}
// Explicit itineraries can cross the atlas. Check every transition against
// the same directed turn table used by the random sampler.
static inline int itinerary(Trip *w, const int *path, int n, int horizon,
                            int van) {
  if (n < 1 || n > MAX_PATH || horizon < 1 || horizon > 36000 || van < 0 ||
      van > 1)
    return 0;
  double end = 0;
  for (int i = 0; i < n; i++) {
    int id = path[i];
    if (id < 0 || id >= EDGES) return 0;
    const double *e = edge_at(id);
    if (i + 1 < n) {
      int valid = 0;
      for (int j = 0; j < (int)e[COUNT]; j++)
        if (graph[EDGES * STRIDE + (int)e[FIRST] + j] == path[i + 1]) valid = 1;
      if (!valid) return 0;
    }
    end += e[LENGTH];
    w->path[i] = id;
    w->end[i] = end;
  }
  w->n = n;
  w->horizon = horizon;
  w->van = van;
  return 1;
}
static inline int segment(const Trip *w, int k, double s) {
  while (k + 1 < w->n && s >= w->end[k]) k++;
  return k;
}
static inline const double *road(const Trip *w, int k) {
  return edge_at(w->path[k]);
}
static inline double length_of(const Trip *w) { return w->end[w->n - 1]; }
// Lane coordinates in Trip and Cars are signed offsets in metres, positive
// left.
static inline double pavement(const Trip *w, int k) {
  return graph[VALUES - EDGES + w->path[k]];
}
static inline double margin_at(const Trip *w, int k) {
  return fabs(pavement(w, k)) / 2 - 0.9;
}
static inline double lane_center(const Trip *w, int k, int lane) {
  double width = pavement(w, k);
  double available = fabs(width) * (width < 0 ? 0.5 : 1);
  double center =
      -fabs(width) / 2 + (lane + 0.5) * available / road(w, k)[LANES];
  double m = margin_at(w, k);
  return fmax(-m, -fmax(-m, -center));
}
static inline void depart(Trip *w, unsigned seed) {
  w->seed = seed;
  w->k = w->tick = w->reason = w->invalid = w->contact = 0;
  w->station = w->accel = 0;
  w->lane = lane_center(w, 0, 0);
  w->speed = road(w, 0)[LIMIT] * 0.7;
  for (int i = 0; i < CARS; i++) {
    double s = 24 + 55 * i + mix(seed + i) % 18;
    w->cars.x[i] = s;
    int k = w->cursor[i] = segment(w, 0, s);
    const double *e = road(w, k);
    w->cars.lane[i] = lane_center(w, k, i % (int)e[LANES]);
    w->cars.speed[i] = w->cars.goal[i] =
        e[LIMIT] * (0.55 + 0.05 * (mix(seed + i + 13) % 10));
  }
}
// Pedestrian, cyclist and cross traffic occupancy windows in deciseconds.
// Derive phase from the shared node so the same crossing has one clock.
static inline int hazard(const Trip *w, int k, int tick) {
  const double *e = road(w, k);
  int phase = (mix(w->seed + (unsigned)e[TO]) + tick) % 120;
  if (e[CROSS] && phase < 30) return 1;
  if (e[CROSS] && phase >= 60 && phase < 73) return 2;
  return e[JUNCTION] && phase >= 85 && phase < 110 ? 3 : 0;
}
static inline double shift(double lane, double target) {
  return lane < target ? -fmax(-target, -lane - 0.272)
                       : fmax(target, lane - 0.272);
}
static inline void neighbors(Trip *w, Accelerate apply) {
  Cars *cars = &w->cars;
  Interaction req;
  for (int i = 0; i < CARS; i++) {
    int k = w->cursor[i];
    const double *e = road(w, k);
    int target = (w->tick / 80 + i + w->seed) % (int)e[LANES];
    if (k + 1 < w->n && road(w, k + 1)[LANES] == 1 &&
        w->end[k] - cars->x[i] < 20)
      target = 0;
    cars->lane[i] = shift(cars->lane[i], lane_center(w, k, target));
    cars->goal[i] = e[LIMIT] * (0.55 + 0.05 * (mix(w->seed + i + 13) % 10));
  }
  for (int i = 0; i < CARS; i++) {
    double x = cars->x[i], gap = 1e8, lead = 0;
    for (int j = 0; j < CARS; j++) {
      double d = cars->x[j] - x;
      if (d > 0 && d < gap && fabs(cars->lane[i] - cars->lane[j]) < 1.97) {
        gap = d;
        lead = cars->speed[j];
      }
    }
    if (w->station > x && w->station - x < gap &&
        fabs(cars->lane[i] - w->lane) < 1.97) {
      gap = w->station - x;
      lead = w->speed;
    }
    for (int k = w->cursor[i]; k < w->n && w->end[k] - x < 45; k++) {
      double d = w->end[k] - x;
      if (d > 0 && d < gap && hazard(w, k, w->tick)) {
        gap = d;
        lead = 0;
        break;
      }
    }
    req.gap[i] = fmax(0.1, gap - 4.6);
    req.closing[i] = cars->speed[i] - lead;
  }
  apply(cars, &req);
  for (int i = 0; i < CARS; i++) {
    double v = cars->speed[i];
    cars->speed[i] = fmax(0, v + 0.1 * req.acceleration[i]);
    cars->x[i] += 0.05 * (v + cars->speed[i]);
    w->cursor[i] = segment(w, w->cursor[i], cars->x[i]);
    double m = margin_at(w, w->cursor[i]);
    cars->lane[i] = fmax(-m, -fmax(-m, -cars->lane[i]));
  }
}
// Route progress, contact and reward for the executed sample.
static inline double city_finish(Trip *w, double before, double old,
                                 const double *e, unsigned char *visited) {
  double v = w->speed;
  for (int k = w->k; k < w->n; k++) {
    if (visited) visited[w->path[k]] = 1;
    if (w->end[k] > w->station) break;
    if (!w->contact) w->contact = hazard(w, k, w->tick);
    if (k + 1 < w->n) w->k = k + 1;
  }
  for (int i = 0; i < CARS; i++)
    if (!w->contact && w->cars.x[i] < length_of(w) &&
        fabs(w->cars.x[i] - w->station) < 4.6 &&
        fabs(w->cars.lane[i] - w->lane) < 1.8)
      w->contact = 4 + i;
  w->tick++;
  w->reason = w->contact                   ? 1
              : w->station >= length_of(w) ? 2
              : w->tick >= w->horizon      ? 3
                                           : 0;
  return (w->station - before) / 2 - 0.1 * fmax(0, v - e[LIMIT]) -
         0.005 * w->accel * w->accel - (0.1 / 3.4) * fabs(old - w->lane) -
         0.5 * w->invalid +
         (w->reason == 1   ? -100
          : w->reason == 2 ? 100
                           : 0);
}
static inline void trace_city(const Trip *w, int action, double reward,
                              double *out) {
  const double *e = road(w, w->k);
  double s = w->station - (w->k ? w->end[w->k - 1] : 0);
  *out++ = e[X] + s * e[DX] - w->lane * e[DY];
  *out++ = e[Y] + s * e[DY] + w->lane * e[DX];
  *out++ = w->station;
  *out++ = w->speed;
  *out++ = w->lane;
  *out++ = w->accel;
  *out++ = w->tick;
  *out++ = w->path[w->k];
  *out++ = w->reason;
  *out++ = w->contact;
  *out++ = action;
  *out++ = w->invalid;
  *out++ = reward;
  *out++ = length_of(w);
  *out++ = e[LIMIT];
  *out++ = w->k;
  for (int i = 0; i < CARS; i++) {
    *out++ = w->cars.x[i];
    *out++ = w->cars.speed[i];
    *out++ = w->cars.lane[i];
  }
}
