#pragma once
typedef float obs_t;
#include "drive.h"
#include "pufferenv.h"

#define ACT_SIZES {J_ACTIONS}
#define OBS_SIZE J_OBS
#define NUM_ATNS 1

struct Log {
  float perf, score, episode_length, n;
};
struct Env {
  Log log;
  Agent agents[1];
  int tag, boundary_reached, num_agents;
  unsigned int rng;
  Drive drive;
  double episode_return;
  // Keep the terminal sample for SB3's timeout bootstrap and replay checks.
  Drive last;
};

void puf_init(Env *env, Dict *kwargs) {
  (void)kwargs;
  env->log = (Log){0};
  env->num_agents = 1;
  env->agents[0].policy = 0;
  env->agents[0].action_mask = NULL;
}

void puf_reset(Env *env) {
  env->drive = j_start();
  env->episode_return = 0;
  j_observe(&env->drive, env->agents[0].observations);
}

void puf_step(Env *env) {
  Agent *agent = &env->agents[0];
  float action = agent->actions[0];
  int index = action >= 0 && action < J_ACTIONS ? (int)action : 2;
  double reward = j_step(&env->drive, index);
  env->episode_return += reward;
  env->last = env->drive;
  agent->rewards[0] = reward;
  agent->terminals[0] = env->drive.collision;
  if (env->drive.collision || env->drive.tick == J_TICKS) {
    env->log.n++;
    env->log.episode_length += env->drive.tick;
    env->log.perf += !env->drive.collision;
    env->log.score += env->episode_return;
    puf_reset(env);
  } else {
    j_observe(&env->drive, agent->observations);
  }
}

void puf_log(Log *log, Dict *out) {
  dict_set(out, "perf", log->perf);
  dict_set(out, "score", log->score);
  dict_set(out, "episode_length", log->episode_length);
  dict_set(out, "n", log->n);
}
void puf_close(Env *env) { (void)env; }
void puf_render(Env *env) { (void)env; }
