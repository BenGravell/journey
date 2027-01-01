#include <assert.h>
#include <string.h>
#include "frenet.c"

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
    near_value(sample_axis(&f->plan.d, 5).p, side * margin_at(&f->trip, 0));
  }
  a[9] = NAN;
  assert(isnan(fr_step(f, a, obs, &reason)));
  fr_free(f);
}
