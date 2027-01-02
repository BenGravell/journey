#include "city.h"
#include <assert.h>
int main(void) {
  ActorBox a = {0, 0, 1, 0, 2.3, .9};
  ActorBox b = {4.6, 0, -1, 0, 2.3, .9};
  assert(actor_box_hit(a, b));
  b.x = 4.61;
  assert(!actor_box_hit(a, b));
  b = (ActorBox){0, 2, 0, 1, 2.3, .9};
  assert(actor_box_hit(a, b));
  b.y = 3.21;
  assert(!actor_box_hit(a, b));
  ActorBox c, d;
  int found = 0;
  for (int t = 0; t < 120; t++) {
    int type = crossing_actor(7, 42, 1, 1, t, 10, &c);
    int same = crossing_actor(7, 42, 1, 1, t, 10, &d);
    assert(type == same);
    if (type) {
      assert(c.y == d.y);
      found |= 1 << type;
    }
  }
  assert(found == 14);

  // The middle car starts oncoming, then leaves at the one-way boundary.
  Trip w = {.n = 2, .path = {0, 1}, .end = {50, 500}};
  for (int i = 0; i < 2; i++) {
    double *e = graph + i * STRIDE;
    e[X] = i * 50;
    e[DX] = 1;
    e[LENGTH] = i ? 450 : 50;
    e[LANES] = 1;
    e[LIMIT] = 10;
    graph[VALUES - EDGES + i] = i ? -7 : 7;
  }
  depart(&w, 23);
  assert(left_limit(&w, 0) > 0 && left_limit(&w, 1) == 0);
  assert(w.cars.direction[1] == -1 && w.cars.lane[1] > 0);
  double before = w.cars.x[1];
  neighbors(&w, scalar);
  assert(w.cars.x[1] < before);
  w.cars.x[1] = 50.01;
  neighbors(&w, scalar);
  assert(w.cars.x[1] < 0);

  // A crossing actor can pass outside the ego box even at the same station.
  graph[CROSS] = 1;
  w.station = 50;
  w.k = 1;
  w.lane = 0;
  for (int i = 0; i < CARS; i++)
    w.cars.x[i] = -1;
  int misses = 0, hits = 0;
  for (w.tick = 0; w.tick < 120; w.tick++) {
    if (hazard(&w, 0, w.tick) != 1)
      continue;
    if (contact_at(&w, 0) == 1)
      hits++;
    else
      misses++;
  }
  assert(hits && misses);
  return 0;
}
