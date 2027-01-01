#include "traffic.h"

#include <assert.h>

int main(void) {
  World w = {0};
  freeway_reset(&w, 0);
  // Synthetic stopped lead ahead of an isolated follower.
  for (int i = 0; i < CARS; i++) {
    w.traffic.x[i] = 35 + i * 20;
    w.traffic.lane[i] = i;
    w.traffic.speed[i] = w.traffic.goal[i] = 10;
  }
  w.ego.station = 45;
  w.ego.speed = 0;
  for (int k = 0; k < 50; k++) traffic_step(&w, scalar);
  assert(w.traffic.speed[0] == 0 && w.traffic.x[0] < 45);
  double stopped = w.traffic.x[0];
  w.ego.station = 0;
  for (int k = 0; k < 10; k++) traffic_step(&w, scalar);
  assert(w.traffic.speed[0] > 1 && w.traffic.x[0] > stopped);
}
