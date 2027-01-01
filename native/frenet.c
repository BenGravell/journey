#include <stdio.h>
#include <stdlib.h>

#include "observation.h"
int fr_load(const char *file) {
  FILE *fp = fopen(file, "rb");
  if (!fp) return 0;
  int ok =
      fread(graph, sizeof(double), VALUES, fp) == VALUES && fgetc(fp) == EOF;
  fclose(fp);
  return ok;
}
// Include two long multilane approaches in addition to the city suite.
static const int passing[] = {200, 837};
int fr_held(int i) {
  return i >= 0 && i < 8 ? held[i] : i >= 8 && i < 10 ? passing[i - 8] : -1;
}
Frenet *fr_new(unsigned seed) {
  Frenet *f = calloc(1, sizeof(*f));
  if (f) {
    f->next = seed;
    f->apply = dispatch(0);
  }
  return f;
}
void fr_free(Frenet *f) { free(f); }
int fr_reset(Frenet *f, int start, unsigned seed, float *obs) {
  if (start < -1 || start >= EDGES) return 0;
  if (start < 0) {
    seed = f->next;
    f->next += 0x9e3779b9u;
    for (unsigned i = 0; i < 32; i++) {
      start = mix(seed + i) % EDGES;
      if (!reserved(start) && start != passing[0] && start != passing[1] &&
          route(&f->trip, start, seed))
        break;
      if (i == 31) start = 0;
    }
  }
  fr_depart(f, start, seed);
  fr_observe(f, obs);
  return 1;
}
int fr_route(Frenet *f, const int *path, int n, unsigned seed, int ticks,
             int van, float *obs) {
  if (!itinerary(&f->trip, path, n, ticks, van)) return 0;
  fr_begin(f, seed);
  fr_observe(f, obs);
  return 1;
}
float fr_step(Frenet *f, const float *a, float *obs, int *reason) {
  if (f->trip.reason) return NAN;
  for (int i = 0; i < FR_ACTIONS; i++)
    if (!isfinite(a[i])) return NAN;
  double reward = execute(f, a);
  fr_observe(f, obs);
  *reason = f->trip.reason;
  return (float)reward;
}
void fr_frame(Frenet *f, double *out) { fr_trace(f, out); }

int fr_sample(const Frenet *f, double t, double out[6]) {
  if (!f->trip.tick || !(t >= 0 && t <= 5)) return 0;
  Sample s = longitudinal(&f->plan, t), d = sample_axis(&f->plan.d, t);
  out[0] = s.p;
  out[1] = s.v;
  out[2] = s.a;
  out[3] = d.p;
  out[4] = d.v;
  out[5] = d.a;
  return 1;
}

int fr_start(const Frenet *f) { return f->trip.path[0]; }
unsigned fr_seed(const Frenet *f) { return f->trip.seed; }
