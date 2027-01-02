#pragma once
#include "city.h"
#include "frenet.h"

typedef struct {
  double p, v, a;
} Sample;
typedef struct {
  double p, v, c[4], skew, a[7];
} Axis;
typedef struct {
  Axis s, d;
  double stop;
  int age;
} Motion;
struct Frenet {
  Trip trip;
  Motion plan;
  double lateral_v, lateral_a, reward, stall_cost;
  int training_horizon, profiling;
  double elapsed[3];
  unsigned next;
  Accelerate apply;
};

static inline double clip(double x, double lo, double hi) {
  return x < lo ? lo : x > hi ? hi : x;
}
// Expand sum c_i P_i(z), z=2*(u+k*u*(1-u))-1, u=t/5.
// The monotone phase warp leaves constant physical acceleration invariant.
static inline Axis axis(double p, double v, double c0, double c1, double c2,
                        double c3, double k) {
  Axis a = {p, v, {c0, c1, c2, c3}, k, {0}};
  const double z[3] = {-1, 2 + 2 * k, -2 * k};
  a.a[0] = c0 - 0.5 * c2;
  for (int i = 0; i < 3; i++) {
    a.a[i] += (c1 - 1.5 * c3) * z[i];
    for (int j = 0; j < 3; j++) {
      a.a[i + j] += 1.5 * c2 * z[i] * z[j];
      for (int h = 0; h < 3; h++)
        a.a[i + j + h] += 2.5 * c3 * z[i] * z[j] * z[h];
    }
  }
  return a;
}
static inline Sample sample_axis(const Axis *a, double t) {
  double u = t / 5, acc = 0, dv = 0, ds = 0;
  for (int i = 6; i >= 0; i--) {
    double v = a->a[i] / (i + 1);
    acc = acc * u + a->a[i];
    dv = dv * u + v;
    ds = ds * u + v / (i + 2);
  }
  return (Sample){a->p + t * (a->v + t * ds), a->v + t * dv, acc};
}
// Solve the two remaining coefficients for exact terminal position and rate.
// At t=5 the P1 velocity integral is 5*k/3, its double integral 25*(k-1)/6.
static inline Axis lateral(double p, double v, double end, double speed,
                           double c2, double c3, double k) {
  Axis higher = axis(p, v, 0, 0, c2, c3, k);
  Sample q = sample_axis(&higher, 5);
  double dv = (speed - q.v) / 5, ds = (end - q.p) / 25;
  double c1 = 3 * dv - 6 * ds;
  return axis(p, v, dv - k * c1 / 3, c1, c2, c3, k);
}
static inline Sample longitudinal(const Motion *m, double t) {
  if (t < m->stop)
    return sample_axis(&m->s, t);
  return (Sample){sample_axis(&m->s, m->stop).p, 0, 0};
}
static inline int station_plan(Motion *m, const Trip *w, const double *u,
                               double scale) {
  double drive = w->van ? 1.65 : 3, brake = w->van ? 4.8 : 6;
  m->s = axis(w->station, w->speed, scale * u[0] * (u[0] < 0 ? brake : drive),
              2 * scale * u[1], 2 * scale * u[2], 2 * scale * u[3], .8 * u[4]);
  m->stop = 6;
  double last = w->station;
  for (int i = 0; i <= 100; i++) {
    double t = i / 20.;
    Sample s = sample_axis(&m->s, t);
    if (s.a < -brake - 1e-8 || s.a > drive + 1e-8 ||
        s.v > (w->van ? 23 : 32) + 1e-8)
      return 0;
    if (s.v < 0 || (s.v == 0 && s.a < 0)) {
      double lo = fmax(0, t - .05), hi = t;
      for (int j = 0; j < 40; j++) {
        double mid = (lo + hi) * .5;
        if (sample_axis(&m->s, mid).v > 0)
          lo = mid;
        else
          hi = mid;
      }
      m->stop = lo;
      break;
    }
    if (s.p < last - 1e-8)
      return 0;
    last = s.p;
  }
  return 1;
}
static inline int inside(const Trip *w, int k, double d) {
  return d >= right_limit(w, k) - 1e-7 && d <= left_limit(w, k) + 1e-7;
}
static inline int fits(const Trip *w, const Motion *m) {
  int k = w->k;
  for (int i = 0; i <= 200; i++) {
    double t = i / 40.;
    Sample s = longitudinal(m, t), d = sample_axis(&m->d, t);
    if (fabs(d.a) > 3.000001 || fabs(d.v) > 2.500001)
      return 0;
    // Check both sides of each width change, even on sub-sample edges.
    while (k + 1 < w->n && s.p >= w->end[k]) {
      double lo = (i - 1) / 40., hi = t;
      for (int j = 0; j < 20; j++) {
        double mid = (lo + hi) / 2;
        if (longitudinal(m, mid).p < w->end[k])
          lo = mid;
        else
          hi = mid;
      }
      double offset = sample_axis(&m->d, hi).p;
      if (!inside(w, k, offset) || !inside(w, k + 1, offset))
        return 0;
      k++;
    }
    if (!inside(w, k, d.p))
      return 0;
    if (s.p >= length_of(w))
      break;
  }
  return 1;
}
static inline Motion choose(Frenet *f, const float *actions) {
  Trip *w = &f->trip;
  Motion m;
  double u[FR_ACTIONS];
  for (int i = 0; i < FR_ACTIONS; i++)
    u[i] = clip(actions[i], -1, 1);
  double scales[] = {1, .5, .25, 0};
  w->invalid = 0;
  m.age = 0;
  for (int i = 0; i < 4; i++) {
    if (!station_plan(&m, w, u, scales[i]))
      continue;
    double end = longitudinal(&m, 5).p;
    int k = segment(w, w->k, end);
    double right = right_limit(w, k), left = left_limit(w, k);
    double center = (left + right) / 2, target = u[5] * (left - right) / 2;
    for (int j = 0; j < 4; j++) {
      double a = scales[j];
      m.d = lateral(w->lane, f->lateral_v, center + a * target, a * u[6],
                    a * u[7], a * u[8], .8 * u[9]);
      if (fits(w, &m)) {
        w->invalid = i || j;
        return m;
      }
    }
  }
  w->invalid = 1;
  if (f->plan.age < 50)
    return f->plan;
  // Emergency stop when a new curve cannot fit and the previous one expired.
  double brake[FR_ACTIONS] = {-1};
  station_plan(&m, w, brake, 1);
  m.d = axis(w->lane, 0, 0, 0, 0, 0, 0);
  return m;
}
static inline void fr_begin(Frenet *f, unsigned seed) {
  depart(&f->trip, seed);
  f->lateral_v = f->lateral_a = f->reward = 0;
  f->plan.age = 50;
}
static inline void fr_depart(Frenet *f, int id, unsigned seed) {
  route(&f->trip, id, seed);
  fr_begin(f, seed);
}
static inline double execute(Frenet *f, const float *actions) {
  Trip *w = &f->trip;
  f->plan = choose(f, actions);
  double t = ++f->plan.age / 10.;
  Sample s = longitudinal(&f->plan, t), d = sample_axis(&f->plan.d, t);
  double before = w->station, old = w->lane;
  const double *e = road(w, w->k);
  neighbors(w, f->apply);
  w->station = clip(s.p, before, length_of(w));
  w->speed = fmax(0, s.v);
  w->accel = s.a;
  int k = segment(w, w->k, w->station);
  w->lane = clip(d.p, right_limit(w, k), left_limit(w, k));
  f->lateral_v = d.v;
  f->lateral_a = d.a;
  f->reward = city_finish(w, before, old, e, d.v, 0) - .005 * d.a * d.a;
  // Taper the idle cost to zero at 3 m/s to preserve slow approaches.
  f->reward -= f->stall_cost * fmax(0, 1 - w->speed / 3);
  return f->reward;
}
static inline void fr_trace(const Frenet *f, double *out) {
  trace_city(&f->trip, -1, f->reward, out);
  const Motion *p = &f->plan;
  out[40] = f->lateral_v;
  out[41] = f->lateral_a;
  for (int i = 0; i < 4; i++) {
    out[42 + i] = p->s.c[i];
    out[46 + i] = p->d.c[i];
  }
  out[50] = p->s.skew;
  out[51] = p->d.skew;
  out[52] = p->age;
  out[53] = p->stop;
  out[54] = margin_at(&f->trip, f->trip.k);
  out[55] = p->d.v;
}
