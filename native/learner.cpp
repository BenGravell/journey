#include "frenet.h"
#include <rl_tools/operations/cpu_mux.h>
#include <rl_tools/nn/optimizers/adam/instance/operations_generic.h>
#include <rl_tools/nn/layers/standardize/operations_generic.h>
#include <rl_tools/nn_models/mlp_unconditional_stddev/operations_generic.h>
#include <rl_tools/nn_models/sequential/operations_generic.h>
#include <rl_tools/nn/optimizers/adam/operations_generic.h>
#include <memory>
#include <iostream>
#include <chrono>
#include <fstream>
#include <vector>

namespace rlt = rl_tools;
using Device = rlt::devices::DEVICE_FACTORY<>;
using Index = Device::index_t;
using Policy = rlt::numeric_types::Policy<float>;
using Rng = Device::SPEC::RANDOM::ENGINE<>;
namespace journey {
struct Env {
  using T = float;
  using TI = Index;
  struct Observation {
    static constexpr TI DIM = FR_OBS;
  };
  using ObservationPrivileged = Observation;
  struct Parameters {};
  struct State {
    float obs[FR_OBS];
    float reward;
    int reason;
  };
  static constexpr TI N_AGENTS = 1, ACTION_DIM = FR_ACTIONS,
                      EPISODE_STEP_LIMIT = FR_TICKS;
  Frenet *world;
};
using World = std::unique_ptr<Frenet, decltype(&fr_free)>;
std::vector<World> worlds;
unsigned seed;
double stall_cost = FR_STALL_COST;
int horizon = FR_TICKS;
// RLtools copies environment handles into its runner. Keep one owner per slot.
void malloc(Device &, Env &e) {
  worlds.emplace_back(fr_new(seed + unsigned(worlds.size()) * 0x85ebca6bu),
                      fr_free);
  if (!worlds.back())
    throw std::bad_alloc();
  e.world = worlds.back().get();
  if (!fr_set_stall_cost(e.world, stall_cost) ||
      !fr_set_horizon(e.world, horizon))
    throw std::runtime_error("invalid training configuration");
}
void init(Device &, Env &) {}
void free(Device &, Env &) {}
void sample_initial_parameters(Device &, Env &, Env::Parameters &, Rng &) {}
void sample_initial_state(Device &, Env &e, Env::Parameters &, Env::State &s,
                          Rng &) {
  if (!fr_reset(e.world, -1, 0, s.obs))
    throw std::runtime_error("invalid start");
}
template <class M>
void observe(Device &, const Env &, const Env::Parameters &,
             const Env::State &s, Env::Observation, M &out, Rng &) {
  for (Index i = 0; i < FR_OBS; i++)
    rlt::set(out, 0, i, s.obs[i]);
}
template <class M>
float step(Device &, Env &e, const Env::Parameters &, const Env::State &,
           const M &a, Env::State &next, Rng &) {
  float action[FR_ACTIONS];
  for (Index i = 0; i < FR_ACTIONS; i++)
    action[i] = rlt::get(a, 0, i);
  next.reward = fr_step(e.world, action, next.obs, &next.reason);
  if (!std::isfinite(next.reward))
    throw std::runtime_error("invalid action or reward");
  return 0.1f;
}
bool terminated(Device &, const Env &, const Env::Parameters &,
                const Env::State &s, Rng &) {
  return s.reason != 0;
}
template <class M>
float reward(Device &, const Env &, const Env::Parameters &, const Env::State &,
             const M &, const Env::State &s, Rng &) {
  return s.reward;
}
} // namespace journey
#include <rl_tools/rl/algorithms/ppo/loop/core/config.h>
#include <rl_tools/rl/algorithms/ppo/loop/core/operations_generic.h>
namespace core = rlt::rl::algorithms::ppo::loop::core;
struct Params : core::DefaultParameters<Policy, Index, journey::Env> {
  static constexpr Index N_ENVIRONMENTS = 128,
                         ON_POLICY_RUNNER_STEPS_PER_ENV = 64, BATCH_SIZE = 1024;
  static constexpr Index DATASET_SIZE =
      N_ENVIRONMENTS * ON_POLICY_RUNNER_STEPS_PER_ENV;
  struct PPO_PARAMETERS
      : rlt::rl::algorithms::ppo::DefaultParameters<Policy, Index, BATCH_SIZE> {
    static constexpr Index N_EPOCHS = 4;
    static constexpr float INITIAL_ACTION_STD = 0.5f;
  };
};
using Config = core::Config<Policy, Index, Rng, journey::Env, Params,
                            core::ConfigApproximatorsSequential, true>;
using Loop = Config::State<Config>;
#include <iomanip>

// Inference-only checkpoint. The actor standardizer is identity and evaluation
// uses the Gaussian mean, so only the dense layers are needed.
template <class Layer>
void transfer(Device &device, Layer &layer, int inputs, int outputs,
              std::fstream &file, bool save) {
  auto scalar = [&](auto &tensor, auto... index) {
    float value = rlt::get(device, tensor, index...);
    if (save)
      file.write(reinterpret_cast<char *>(&value), sizeof(value));
    else {
      file.read(reinterpret_cast<char *>(&value), sizeof(value));
      rlt::set(device, tensor, value, index...);
    }
    if (!file || !std::isfinite(value))
      throw std::runtime_error("invalid weights");
  };
  for (int i = 0; i < outputs; i++) {
    scalar(layer.biases.parameters, i);
    for (int j = 0; j < inputs; j++)
      scalar(layer.weights.parameters, i, j);
  }
}
void checkpoint(Device &d, Loop &loop, const char *path, bool save) {
  std::fstream f(path,
                 std::ios::binary | (save ? std::ios::out : std::ios::in));
  std::string version = "Journey-v0/2/200-64-64-10/relu";
  if (save)
    f.write(version.data(), version.size());
  else {
    std::string tag(version.size(), ' ');
    f.read(tag.data(), tag.size());
    if (tag != version)
      throw std::runtime_error("wrong actor type");
  }
  static_assert(Params::ACTOR_HIDDEN_DIM == 64 &&
                Params::ACTOR_NUM_LAYERS == 3 &&
                !Params::NORMALIZE_OBSERVATIONS);
  auto &net = rlt::get_last_layer(loop.ppo.actor);
  transfer(d, net.input_layer, FR_OBS, 64, f, save);
  transfer(d, net.hidden_layers[0], 64, 64, f, save);
  transfer(d, net.output_layer, 64, FR_ACTIONS, f, save);
  if (!save && f.peek() != EOF)
    throw std::runtime_error("trailing actor data");
}
void evaluate(Device &device, Loop &loop, const char *path,
              const std::string &policy = "actor", unsigned eval_seed = 1001,
              bool summary = false) {
  std::ofstream file(path);
  file << std::setprecision(17);
  journey::World world(fr_new(0), fr_free);
  if (!world)
    throw std::bad_alloc();
  rlt::Matrix<rlt::matrix::Specification<float, Index, 1, FR_OBS, false>> input;
  rlt::Matrix<rlt::matrix::Specification<float, Index, 1, FR_ACTIONS, false>>
      output;
  for (int i = 0; fr_held(i) >= 0; i++) {
    float obs[FR_OBS], a[FR_ACTIONS];
    if (!fr_reset(world.get(), fr_held(i), eval_seed + i, obs))
      throw std::runtime_error("invalid held start");
    int reason = 0, ticks = 0, stopped = 0, adjusted = 0;
    double total_reward = 0, frame[FR_FRAME] = {};
    while (!reason) {
      if (policy == "actor") {
        for (int j = 0; j < FR_OBS; j++)
          rlt::set(input, 0, j, obs[j]);
        auto x = rlt::to_tensor(device, input);
        auto y = rlt::to_tensor(device, output);
        rlt::evaluate(device, loop.ppo.actor, x, y, loop.actor_eval_buffers,
                      loop.rng);
      }
      if (!summary)
        file << i;
      for (int j = 0; j < FR_ACTIONS; j++) {
        a[j] = policy == "actor" ? rlt::get(output, 0, j) : 0;
        if (policy == "brake" && j == 0)
          a[j] = -1;
        if (!summary)
          file << ',' << a[j];
      }
      float reward = fr_step(world.get(), a, obs, &reason);
      if (!std::isfinite(reward))
        throw std::runtime_error("invalid evaluation");
      total_reward += reward;
      fr_frame(world.get(), frame);
      ticks++;
      stopped += frame[3] < 0.5;
      adjusted += frame[11] != 0;
      if (!summary) {
        for (double x : frame)
          file << ',' << x;
        file << '\n';
      }
    }
    if (summary) {
      file << i << ',' << fr_held(i) << ',' << eval_seed + i << ',' << ticks
           << ',' << frame[2] << ',' << stopped * 0.1 << ',' << total_reward
           << ',' << adjusted << ',' << reason << '\n';
    }
  }
  if (!file)
    throw std::runtime_error("failed to write evaluation");
}
int main(int argc, char **argv) {
  if ((argc != 5 && argc != 9) || !fr_load("stockholm.bin"))
    return 1;
  if (argc == 9) {
    journey::stall_cost = std::stod(argv[5]);
    journey::horizon = std::stoi(argv[6]);
    std::string policy = argv[7];
    if (policy != "coast" && policy != "brake" && policy != "actor")
      return 1;
  }
  unsigned iterations = std::stoul(argv[1]);
  journey::seed = std::stoul(argv[2]);
  Device device;
  Loop loop;
  rlt::malloc(device, loop);
  rlt::init(device, loop, journey::seed);
  if (iterations) {
    double before[3] = {}, after[3] = {};
    auto profile = [](double *totals) {
      for (auto &world : journey::worlds) {
        double seconds[3];
        fr_profile(world.get(), seconds);
        for (int j = 0; j < 3; j++)
          totals[j] += seconds[j];
      }
    };
    profile(before);
    auto start = std::chrono::steady_clock::now();
    for (unsigned i = 0; i < iterations; i++) {
      if (i == iterations / 2 && journey::horizon != FR_TICKS)
        for (auto &world : journey::worlds)
          if (!fr_set_horizon(world.get(), FR_TICKS))
            throw std::runtime_error("invalid horizon");
      rlt::step(device, loop);
    }
    double elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    std::cout << "seconds " << elapsed << std::endl;
    profile(after);
    std::cout << "profile " << after[0] - before[0] << " "
              << after[1] - before[1] << " " << after[2] - before[2]
              << std::endl;
    checkpoint(device, loop, argv[3], true);
  } else if (argc == 5 || std::string(argv[7]) == "actor")
    checkpoint(device, loop, argv[3], false);
  evaluate(device, loop, argv[4], argc == 9 ? argv[7] : "actor",
           argc == 9 ? std::stoul(argv[8]) : 1001, argc == 9);
  rlt::free(device, loop);
}
