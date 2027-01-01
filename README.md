# Journey

Drive through Stockholm, inspect the planner’s choices and run the same expert simulation headlessly. This standalone extraction comes from Kinegami at commit 204f907. It includes a local map and does not require the story corpus or an API key.

## Run locally

Use Node.js 24 and npm in this checkout.

```sh
npm ci
npm run dev
```

Open the local URL printed by Vite. Select Guide for map controls and planner details. Pause, resume or restart the drive from the toolbar.

## Drive from JavaScript

Run this as an ES module in this checkout with Node 24. No browser, downloaded corpus or running server is required.

```js
import { createSimulation, replay } from 'journey';

const sim = createSimulation({ seed: 23, leg: 0, maxSteps: 30 });
const initial = sim.observe();
console.log(initial.tick, initial.ego.speed);
sim.step('expert');
while (!sim.observe().reason) {
  const menu = sim.actions();
  const choice = menu.find(a => a.lane === 0 && a.acceleration === 0);
  sim.step(choice?.id ?? 'brake');
}
const log = JSON.parse(JSON.stringify(sim.recording()));
console.log(replay(log).ego);
```

See the [episode API](docs/episodes.md) for action IDs, observations, termination and deterministic replay. The existing startMission and stepMission functions still drive the interactive viewer. Kinegami consumes the separate journey/viewer and journey/motion exports. Use **Open replay** in the standalone app to inspect an episode JSON file.

## Reinforcement learning

With Python 3.11+ and Node.js 24 on PATH, install the training extra in a virtual environment and run both algorithms from the repository root.

```sh
python -m pip install ".[train]"
python -m journey_gym.train --algo both --steps 16384 --envs 4 --episodes 6 --eval-horizon 256 --expert --out runs/first
```

[Training and evaluation](docs/training.md) covers CPU installation, Gymnasium, Stable-Baselines3 PPO, Simple Policy Optimization, observations, rewards and replay. Results are saved under the specified run directory.

## Verify and build

```sh
npm test
npm run build
npx playwright install chromium
npm run test:browser
```

The browser test serves the production output at /journey/. Deploy the contents of dist/ as static files. Map tiles load on demand. The atlas and its [optional rebuild tools](docs/stockholm-nvdb.md#rebuild) live here. See the [historical playback profile](docs/stockholm-playback.md) for the original story measurements.

## Embed and release

Import `journey/viewer.css` once and lazy-load `journey/viewer` in a React host. Use `journey/motion` for synchronous figures and `journey` for the headless simulator. The [migration plan](docs/migration.md#phase-6-repository-independence) describes compatibility checks, release tags and rollback.

## Credits

Code is distributed under the [MIT license](LICENSE). Map and third-party material have separate terms.

- [© OpenStreetMap contributors](https://www.openstreetmap.org/copyright), [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/), with road attributes from [Trafikverket NVDB](https://www.nvdb.se/).
- [ESA WorldCover 2021 Sentinel-2 composite](https://esa-worldcover.org/en/data-access), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the in-app guide for imagery processing credits.
- [Colormap notices](src/colormaps/colormap-notices.txt).

See [training throughput](docs/throughput.md) for profiling, parallel workers and optional PufferDrive and OpenGigaFlow interfaces.

The [PufferLib 5 prototype](docs/native.md) runs a five-second Stockholm lane-following task in C, trains with SB3 and exports ordinary viewer recordings. [Freeway-v2](docs/freeway.md) adds reactive traffic, lane changes, SIMD CPU training and held-out replay.
