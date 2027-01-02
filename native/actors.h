#pragma once
#ifdef __wasm__
#define fabs __builtin_fabs
#else
#include <math.h>
#endif

static inline unsigned mix(unsigned x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  return x ^ (x >> 16);
}

// A rectangle with a unit heading vector and half dimensions in metres.
typedef struct {
  double x, y, dx, dy, half_length, half_width;
} ActorBox;

// Separating-axis test, including touching boundaries as contact.
static inline int actor_box_hit(ActorBox a, ActorBox b) {
  double x = b.x - a.x, y = b.y - a.y;
  double axes[4][2] = {
      {a.dx, a.dy}, {-a.dy, a.dx}, {b.dx, b.dy}, {-b.dy, b.dx}};
  for (int i = 0; i < 4; i++) {
    double u = axes[i][0], v = axes[i][1];
    double distance = fabs(x * u + y * v);
    double ra = a.half_length * fabs(a.dx * u + a.dy * v) +
                a.half_width * fabs(-a.dy * u + a.dx * v);
    double rb = b.half_length * fabs(b.dx * u + b.dy * v) +
                b.half_width * fabs(-b.dy * u + b.dx * v);
    if (distance > ra + rb)
      return 0;
  }
  return 1;
}

// Explicit actors move laterally across the road at a node. Their clock is
// keyed by node and seed so adjacent edges see the same crossing. Coordinates
// are road-local (station from the node, lateral offset). The inclusive active
// window places the actor beyond both road edges at either endpoint.
static inline int crossing_actor(unsigned seed, unsigned node, int crossing,
                                 int junction, int tick, double width,
                                 ActorBox *out) {
  int phase = (mix(seed + node) + (unsigned)tick) % 120u;
  int type = 0, start = 0, duration = 1;
  if (crossing && phase < 30) {
    type = 1;
    duration = 29;
  } else if (crossing && phase >= 60 && phase < 73) {
    type = 2;
    start = 60;
    duration = 12;
  } else if (junction && phase >= 85 && phase < 110) {
    type = 3;
    start = 85;
    duration = 24;
  }
  if (!type)
    return 0;
  double half_length = type == 1 ? .35 : type == 2 ? .9 : 2.3;
  double half_width = type == 1 ? .35 : type == 2 ? .35 : .9;
  double span = fabs(width) / 2 + half_length;
  double lateral = -span + 2 * span * (phase - start) / duration;
  *out = (ActorBox){0, lateral, 0, 1, half_length, half_width};
  return type;
}
