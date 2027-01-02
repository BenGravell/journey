#pragma once
#include "actors.h"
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
    if (held[i] == id)
      return 1;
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
    if (end >= 650 || !e[COUNT])
      break;
    int start = mix(seed + w->n) % (int)e[COUNT];
    int next = -1;
    for (int j = 0; j < (int)e[COUNT]; j++) {
      int candidate = (int)
          graph[EDGES * STRIDE + (int)e[FIRST] + (start + j) % (int)e[COUNT]];
      int repeated = 0;
      for (int h = 0; h < w->n; h++)
        if (w->path[h] == candidate)
          repeated = 1;
      if (!repeated) {
        next = candidate;
        break;
      }
    }
    if (next < 0)
      break;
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
    if (id < 0 || id >= EDGES)
      return 0;
    const double *e = edge_at(id);
    if (i + 1 < n) {
      int valid = 0;
      for (int j = 0; j < (int)e[COUNT]; j++)
        if (graph[EDGES * STRIDE + (int)e[FIRST] + j] == path[i + 1])
          valid = 1;
      if (!valid)
        return 0;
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
  while (k + 1 < w->n && s >= w->end[k])
    k++;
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
static inline double right_limit(const Trip *w, int k) {
  return -margin_at(w, k);
}
static inline double left_limit(const Trip *w, int k) {
  return pavement(w, k) < 0 ? 0 : margin_at(w, k);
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
    int direction = w->cars.direction[i] =
        (i % 2 && pavement(w, k) < 0) ? -1 : 1;
    w->cars.lane[i] = direction * lane_center(w, k, i % (int)e[LANES]);
    w->cars.speed[i] = w->cars.goal[i] =
        e[LIMIT] * (0.55 + 0.05 * (mix(seed + i + 13) % 10));
  }
}
static inline int crossing(const Trip *w, int k, int tick, ActorBox *box) {
  const double *e = road(w, k);
  return crossing_actor(w->seed, (unsigned)e[TO], e[CROSS], e[JUNCTION], tick,
                        pavement(w, k), box);
}
static inline int hazard(const Trip *w, int k, int tick) {
  ActorBox box;
  return crossing(w, k, tick, &box);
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
    int direction = cars->direction[i], next = k + direction;
    int target = (w->tick / 80 + i + w->seed) % (int)e[LANES];
    double boundary = direction > 0 ? w->end[k] : (k ? w->end[k - 1] : 0);
    if (next >= 0 && next < w->n && road(w, next)[LANES] == 1 &&
        fabs(boundary - cars->x[i]) < 20)
      target = 0;
    cars->lane[i] = shift(cars->lane[i], direction * lane_center(w, k, target));
    cars->goal[i] = e[LIMIT] * (0.55 + 0.05 * (mix(w->seed + i + 13) % 10));
  }
  for (int i = 0; i < CARS; i++) {
    double x = cars->x[i], gap = 1e8, lead = 0;
    int direction = cars->direction[i];
    for (int j = 0; j < CARS; j++) {
      if (cars->direction[j] != direction)
        continue;
      double d = direction * (cars->x[j] - x);
      if (d > 0 && d < gap && fabs(cars->lane[i] - cars->lane[j]) < 1.97) {
        gap = d;
        lead = cars->speed[j];
      }
    }
    if (direction > 0 && w->station > x && w->station - x < gap &&
        fabs(cars->lane[i] - w->lane) < 1.97) {
      gap = w->station - x;
      lead = w->speed;
    }
    int first = w->cursor[i] - (direction < 0);
    for (int k = first; k >= 0 && k < w->n; k += direction) {
      double d = direction * (w->end[k] - x);
      if (d >= 45)
        break;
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
    int direction = cars->direction[i], k = w->cursor[i];
    cars->x[i] += direction * 0.05 * (v + cars->speed[i]);
    if (direction > 0) {
      k = segment(w, k, cars->x[i]);
    } else {
      while (k && cars->x[i] < w->end[k - 1])
        k--;
      // An oncoming car exits the modeled route before a one-way segment.
      if (pavement(w, k) > 0)
        cars->x[i] = -1;
    }
    w->cursor[i] = k;
    double offset = direction * cars->lane[i];
    cars->lane[i] =
        direction * fmax(right_limit(w, k), -fmax(-left_limit(w, k), -offset));
  }
}
static inline ActorBox vehicle(const Trip *w, int k, double station,
                               double lane, double speed, double lateral_v) {
  const double *e = road(w, k);
  double s = station - (k ? w->end[k - 1] : 0);
  double x = e[X] + s * e[DX] - lane * e[DY];
  double y = e[Y] + s * e[DY] + lane * e[DX];
  double norm = __builtin_sqrt(speed * speed + lateral_v * lateral_v);
  double forward = norm > 0 ? speed / norm : 1;
  double left = norm > 0 ? lateral_v / norm : 0;
  return (ActorBox){
      x,   y, forward * e[DX] - left * e[DY], forward * e[DY] + left * e[DX],
      2.3, .9};
}

static inline int contact_at(const Trip *w, double lateral_v) {
  ActorBox ego = vehicle(w, w->k, w->station, w->lane, w->speed, lateral_v);
  int k = w->k;
  while (k && w->station - w->end[k - 1] <= 5)
    k--;
  for (; k < w->n && w->end[k] - w->station <= 5; k++) {
    ActorBox box;
    int type = crossing(w, k, w->tick, &box);
    if (!type)
      continue;
    const double *e = road(w, k);
    box.x = e[X] + e[LENGTH] * e[DX] - box.y * e[DY];
    box.y = e[Y] + e[LENGTH] * e[DY] + box.y * e[DX];
    box.dx = -e[DY];
    box.dy = e[DX];
    if (actor_box_hit(ego, box))
      return type;
  }
  for (int i = 0; i < CARS; i++) {
    double s = w->cars.x[i];
    if (s < 0 || s >= length_of(w))
      continue;
    ActorBox car = vehicle(w, w->cursor[i], s, w->cars.lane[i],
                           w->cars.direction[i] * w->cars.speed[i], 0);
    if (actor_box_hit(ego, car))
      return 4 + i;
  }
  return 0;
}
// Route progress, contact and reward for the executed sample.
static inline double city_finish(Trip *w, double before, double old,
                                 const double *e, double lateral_v,
                                 unsigned char *visited) {
  double v = w->speed;
  for (int k = w->k; k < w->n; k++) {
    if (visited)
      visited[w->path[k]] = 1;
    if (w->end[k] > w->station)
      break;
    if (k + 1 < w->n)
      w->k = k + 1;
  }
  w->contact = contact_at(w, lateral_v);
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
    *out++ = w->cars.direction[i] * w->cars.speed[i];
    *out++ = w->cars.lane[i];
  }
}
