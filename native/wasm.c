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
