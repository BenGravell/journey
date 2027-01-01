#include "journey.h"

Env *journey_create(int n, float *obs, float *actions, float *rewards,
                    float *terms) {
  Env *batch = calloc(n, sizeof(Env));
  if (!batch) return NULL;
  for (int i = 0; i < n; i++) {
    Env *e = batch + i;
    puf_init(e, NULL);
    Agent *a = e->agents;
    a->observations = obs + i * J_OBS;
    a->actions = actions + i;
    a->rewards = rewards + i;
    a->terminals = terms + i;
  }
  return batch;
}

void journey_reset(Env *batch, int n) {
  for (int i = 0; i < n; i++) puf_reset(batch + i);
}

void journey_step(Env *batch, int n, float *final_obs, unsigned char *done) {
  for (int i = 0; i < n; i++) {
    puf_step(batch + i);
    const Drive *last = &batch[i].last;
    done[i] = last->collision || last->tick == J_TICKS;
    if (done[i]) j_observe(last, final_obs + i * J_OBS);
  }
}

void journey_snapshot(Env *batch, int n, double *out) {
  for (int i = 0; i < n; i++) {
    const Drive *d = &batch[i].last;
    *out++ = d->x;
    *out++ = d->y;
    *out++ = d->heading;
    *out++ = d->speed;
    *out++ = d->station;
    *out++ = d->tick;
  }
}

void journey_free(Env *batch, int n) {
  for (int i = 0; i < n; i++) puf_close(batch + i);
  free(batch);
}
