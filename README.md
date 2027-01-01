# Journey

Drive through Stockholm, inspect the planner’s choices and run the same expert simulation headlessly. This standalone extraction comes from Kinegami at commit 204f907. It includes a local map and does not require the story corpus or an API key.

## Run locally

Use Node.js 24 and npm in this checkout.

```sh
npm ci
npm run dev
```

Open the local URL printed by Vite. Select Guide for map controls and planner details. Pause, resume or restart the drive from the toolbar.

## Headless example

Run this as an ES module inside the checkout. The package is private and the entry points are provisional.

```js
import { startMission, stepMission } from 'journey';

let state = startMission(0, 'stockholm', undefined, 23);
for (let tick = 0; tick < 100 && !state.complete && !state.collision; tick++) {
  state = stepMission(state);
}
console.log(state.time, state.distance, state.ego.speed);
```

The expert currently chooses each action at 10 Hz. External actions and Python training are planned in the [migration plan](docs/migration.md). The React host imports journey/viewer and the lightweight trajectory helpers are available from journey/motion.

## Verify and build

```sh
npm test
npm run build
npx playwright install chromium
npm run test:browser
```

The browser test serves the production output at /journey/. Deploy the contents of dist/ as static files. Map tiles load on demand. The atlas is included in this checkout, while its rebuild scripts still live in Kinegami. The [road data notes](docs/stockholm-nvdb.md) and [historical playback profile](docs/stockholm-playback.md) refer to that original project.

## Credits

Code is distributed under the [MIT license](LICENSE). Map and third-party material have separate terms.

- [© OpenStreetMap contributors](https://www.openstreetmap.org/copyright), [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/), with road attributes from [Trafikverket NVDB](https://www.nvdb.se/).
- [ESA WorldCover 2021 Sentinel-2 composite](https://esa-worldcover.org/en/data-access), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the in-app guide for imagery processing credits.
- [Colormap notices](src/colormaps/colormap-notices.txt).
