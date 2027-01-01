#ifdef FREEWAY
#define JOURNEY_TRACE
#include "freeway.h"
int journey_mode(int mode) {
  Accelerate fn = dispatch(mode);
  if (!fn) return -1;
#ifdef SIMD_X86
  if (fn == avx512) return 512;
  if (fn == avx2) return 2;
#endif
  return 1;
}

int journey_seed(Env *e, int slot, int seed, int fixed, int mode) {
  Accelerate fn = dispatch(mode);
  if (!fn) return 0;
  for (int i = 0; i < SEEDS; i++)
    if (traffic_seeds[i] == seed) {
      e[slot].apply = fn;
      e[slot].initial = e[slot].next = i;
      e[slot].fixed = fixed;
      puf_reset(e + slot);
      return 1;
    }
  return 0;
}
#else
#include "journey.h"
#endif

Env *journey_create(int n, float *obs, float *actions, float *rewards,
                    float *terms) {
  Env *batch = calloc(n, sizeof(Env));
  if (!batch) return NULL;
  for (int i = 0; i < n; i++) {
    Env *e = batch + i;
    puf_init(e, NULL);
    Agent *a = e->agents;
    a->observations = obs + i * OBS_SIZE;
    a->actions = actions + i;
    a->rewards = rewards + i;
    a->terminals = terms + i;
  }
  return batch;
}

void journey_reset(Env *batch, int n) {
  for (int i = 0; i < n; i++) {
#ifdef FREEWAY
    batch[i].next = batch[i].initial;
#endif
    puf_reset(batch + i);
  }
}

void journey_step(Env *batch, int n, float *final_obs, unsigned char *done) {
  for (int i = 0; i < n; i++) {
    puf_step(batch + i);
    const Drive *last = &batch[i].last;
#ifdef FREEWAY
    done[i] = last->collision || last->tick == HORIZON;
    if (done[i])
      memcpy(final_obs + i * FEATURES, batch[i].final, sizeof(batch[i].final));
#else
    done[i] = last->collision || last->tick == J_TICKS;
    if (done[i]) j_observe(last, final_obs + i * OBS_SIZE);
#endif
  }
}

void journey_snapshot(Env *batch, int n, double *out) {
  for (int i = 0; i < n; i++) {
#ifdef FREEWAY
    memcpy(out + i * 45, batch[i].trace, sizeof(batch[i].trace));
#else
    const Drive *d = &batch[i].last;
    *out++ = d->x;
    *out++ = d->y;
    *out++ = d->heading;
    *out++ = d->speed;
    *out++ = d->station;
    *out++ = d->tick;
#endif
  }
}

void journey_free(Env *batch, int n) {
  for (int i = 0; i < n; i++) puf_close(batch + i);
  free(batch);
}
