#include "frenet.c"
#include <assert.h>
#include <string.h>

static void near_value(double x, double y) { assert(fabs(x - y) < 1e-7); }
int main(void) {
  assert(fr_load("stockholm.bin"));
  for (int k = -8; k <= 8; k++) {
    double skew = k * .1;
    Axis a = axis(1, 10, 3, -2, .25, .7, skew);
    for (int i = 0; i <= 50; i++) {
      double u = i / 50., z = 2 * (u + skew * u * (1 - u)) - 1;
      near_value(sample_axis(&a, 5 * u).a, 3 - 2 * z + .125 * (3 * z * z - 1) +
                                               .35 * (5 * z * z * z - 3 * z));
    }
    for (int side = -1; side <= 1; side += 2) {
      Axis d = lateral(1, .2, side * 4.5, -.4, .6, -.2, skew);
      Sample end = sample_axis(&d, 5);
      near_value(end.p, side * 4.5);
      near_value(end.v, -.4);
    }
  }
  Frenet *f = fr_new(42);
  float obs[FR_OBS], again[FR_OBS], a[FR_ACTIONS] = {0};
  int reason;
  assert(fr_reset(f, 200, 23, obs));
  Trip before = f->trip;
  fr_observe(f, again);
  assert(!memcmp(obs, again, sizeof obs));
  assert(!memcmp(&before, &f->trip, sizeof before));
  // Forecast the same ego assumption with the scalar reference kernel.
  for (int i = 0; i < 50; i++) {
    neighbors(&before, scalar);
    before.station =
        clip(before.station + .1 * before.speed, 0, length_of(&before));
    before.tick++;
  }
  float predicted[4 * CARS];
  actors(&before, 0, predicted);
  assert(!memcmp(predicted, obs + FR_TRAFFIC + 3 * 4 * CARS, sizeof predicted));
  for (int side = -1; side <= 1; side += 2) {
    assert(fr_reset(f, 200, 23, obs));
    a[0] = side;
    a[4] = 1;
    a[9] = -1;
    double speed = f->trip.speed;
    assert(isfinite(fr_step(f, a, obs, &reason)));
    near_value(f->plan.s.skew, .8);
    near_value(f->plan.d.skew, -.8);
    near_value(f->trip.speed, speed + (side == 1 ? .3 : -.6));
    double sample[6];
    assert(fr_sample(f, 5, sample));
    if (side == -1) {
      near_value(sample[1], 0);
      near_value(sample[0], speed * speed / 12);
    }
  }
  // On a constant-width road, both extrema reach the car-centre boundary.
  int id = 0;
  while (id < EDGES && (fabs(graph[VALUES - EDGES + id]) < 4 ||
                        fabs(graph[VALUES - EDGES + id]) > 7))
    id++;
  assert(id < EDGES);
  for (int side = -1; side <= 1; side += 2) {
    assert(fr_route(f, &id, 1, 13, 600, 0, obs));
    a[0] = 0;
    a[5] = side;
    a[9] = 0;
    assert(isfinite(fr_step(f, a, obs, &reason)));
    near_value(sample_axis(&f->plan.d, 5).p,
               side < 0 ? right_limit(&f->trip, 0) : left_limit(&f->trip, 0));
  }
  // Check a narrow edge between two ordinary 100 ms samples.
  assert(fr_reset(f, 200, 23, obs));
  Trip *w = &f->trip;
  int narrow = id;
  while (narrow < EDGES && fabs(graph[VALUES - EDGES + narrow]) > 4)
    narrow++;
  assert(narrow < EDGES);
  w->n = 3;
  w->path[0] = w->path[2] = 200;
  w->path[1] = narrow;
  w->end[0] = .41;
  w->end[1] = .42;
  w->end[2] = 100;
  Motion motion = {0};
  motion.stop = 6;
  motion.s = axis(0, 10, 0, 0, 0, 0, 0);
  motion.d = axis(-1.5, 0, 0, 0, 0, 0, 0);
  assert(inside(w, 0, -1.5) && !fits(w, &motion));

  assert(!fr_set_stall_cost(f, NAN) && !fr_set_horizon(f, 0));
  assert(fr_set_horizon(f, 1));
  assert(fr_reset(f, -1, 0, obs));
  assert(isfinite(fr_step(f, a, obs, &reason)) && reason == 3);
  assert(fr_reset(f, 200, 23, obs));
  assert(w->horizon == FR_TICKS);
  w->speed = 0;
  memset(a, 0, sizeof a);
  float idle = fr_step(f, a, obs, &reason);
  assert(fr_set_stall_cost(f, 0));
  assert(fr_reset(f, 200, 23, obs));
  w->speed = 0;
  near_value(fr_step(f, a, obs, &reason) - idle, .15);
  a[9] = NAN;
  assert(isnan(fr_step(f, a, obs, &reason)));
  fr_free(f);
}
