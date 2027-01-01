#pragma once
typedef float obs_t;
#include "pufferenv.h"
#include "traffic.h"

#define ACT_SIZES {N_ACTIONS}
#define OBS_SIZE FEATURES
#define NUM_ATNS 1

struct Log {
  float perf, score, episode_length, n;
};
struct Env {
  Log log;
  Agent agents[1];
  int tag, boundary_reached, num_agents;
  unsigned int rng;
  World world;
  Drive last;
  double episode_return;
  int initial, next, fixed;
  Accelerate apply;
  float final[FEATURES];
  double trace[45];
};

void puf_init(Env *e, Dict *kwargs) {
  (void)kwargs;
  e->num_agents = 1;
  e->agents[0].policy = 0;
  e->agents[0].action_mask = NULL;
  e->initial = e->next = e->rng % TRAIN_SEEDS;
  e->fixed = 0;
  e->apply = dispatch(0);
  e->log = (Log){0};
}

void puf_reset(Env *e) {
  freeway_reset(&e->world, e->next);
  if (!e->fixed) e->next = (e->next + 1) % TRAIN_SEEDS;
  e->episode_return = 0;
  freeway_observe(&e->world, e->agents[0].observations);
}

void puf_step(Env *e) {
  Agent *agent = e->agents;
  float action = agent->actions[0];
  int index = action >= 0 && action < N_ACTIONS ? (int)action : 1;
  World *w = &e->world;
  double reward = freeway_step(w, index, e->apply);
  e->episode_return += reward;
  e->last = w->ego;
  agent->rewards[0] = reward;
  agent->terminals[0] = w->ego.collision;
#ifdef JOURNEY_TRACE
  double *p = e->trace;
  *p++ = w->ego.x;
  *p++ = w->ego.y;
  *p++ = w->ego.heading;
  *p++ = w->ego.speed;
  *p++ = w->ego.station;
  *p++ = w->lateral;
  *p++ = w->ego.tick;
  *p++ = w->contacts;
  *p++ = index;
  memcpy(p, w->terms, sizeof(w->terms));
  memcpy(p + 4, w->poses, sizeof(w->poses));
#endif
  if (w->ego.collision || w->ego.tick == HORIZON) {
    freeway_observe(w, e->final);
    e->log.n++;
    e->log.episode_length += w->ego.tick;
    e->log.perf += !w->ego.collision;
    e->log.score += e->episode_return;
    puf_reset(e);
  } else
    freeway_observe(w, agent->observations);
}
void puf_log(Log *log, Dict *out) {
  dict_set(out, "perf", log->perf);
  dict_set(out, "score", log->score);
  dict_set(out, "episode_length", log->episode_length);
  dict_set(out, "n", log->n);
}
void puf_close(Env *e) { (void)e; }
void puf_render(Env *e) { (void)e; }
