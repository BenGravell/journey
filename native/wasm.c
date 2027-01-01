// Test-only WASM surface. No changes to the production viewer or its assets.
#include "drive.h"
static Drive drive;
static double pose[5];

__attribute__((export_name("reset"))) void reset(void) { drive = j_start(); }

__attribute__((export_name("step"))) double *step(int index) {
  if (index < 0 || index >= J_ACTIONS || drive.tick >= J_TICKS ||
      drive.collision)
    return 0;
  j_step(&drive, index);
  pose[0] = drive.x;
  pose[1] = drive.y;
  pose[2] = drive.heading;
  pose[3] = drive.speed;
  pose[4] = drive.collision;
  return pose;
}
#include "traffic.h"
static World freeway;
static double frame[5 + CARS * 4];
static int ready;

__attribute__((export_name("freeway_reset"))) int reset_world(int seed) {
  ready = 0;
  for (int i = 0; i < SEEDS; i++)
    if (traffic_seeds[i] == seed) {
      freeway_reset(&freeway, i);
      ready = 1;
      break;
    }
  return ready;
}
__attribute__((export_name("freeway_step"))) double *step_world(int index) {
  Drive *d = &freeway.ego;
  if (!ready || index < 0 || index >= N_ACTIONS || d->collision ||
      d->tick >= HORIZON)
    return 0;
  freeway_step(&freeway, index, scalar);
  frame[0] = d->x;
  frame[1] = d->y;
  frame[2] = d->heading;
  frame[3] = d->speed;
  frame[4] = d->collision;
  for (int i = 0; i < CARS; i++)
    for (int j = 0; j < 4; j++) frame[5 + 4 * i + j] = freeway.poses[i][j];
  return frame;
}
