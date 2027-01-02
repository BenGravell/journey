#pragma once
#ifdef __cplusplus
extern "C" {
#endif
enum {
  FR_ACTIONS = 10,
  FR_TICKS = 600,
  FR_FRAME = 56,
  FR_ROAD = 12,
  FR_TRAFFIC = FR_ROAD + 6 * 10,
  FR_OBS = FR_TRAFFIC + 4 * 8 * 4
};
#define FR_STALL_COST 0.15
typedef struct Frenet Frenet;
int fr_load(const char *file);
Frenet *fr_new(unsigned seed);
void fr_free(Frenet *world);
int fr_reset(Frenet *world, int start, unsigned seed, float *obs);
int fr_route(Frenet *world, const int *path, int n, unsigned seed, int ticks,
             int van, float *obs);
float fr_step(Frenet *world, const float *action, float *obs, int *reason);
// Position, velocity and acceleration on both axes at t seconds from plan
// origin.
int fr_sample(const Frenet *world, double seconds, double out[6]);
void fr_frame(Frenet *world, double *out);
int fr_set_stall_cost(Frenet *world, double cost);
// Enables timing and returns cumulative seconds for simulation, observation
// construction excluding forecasts, and forecasts respectively.
void fr_profile(Frenet *world, double seconds[3]);
int fr_set_horizon(Frenet *world, int ticks);
int fr_start(const Frenet *f);
unsigned fr_seed(const Frenet *f);
int fr_held(int i);
#ifdef __cplusplus
}
#endif
