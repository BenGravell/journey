# Stockholm road width and lane data

The simulator uses OpenStreetMap for connectivity and augments the full 11.5 km circle with [Trafikverket NVDB](https://www.nvdb.se/sv/kund/hamta-aktuella-data/). The shipped overlay needs no API key or network access. The source data is available under [Trafikverket's open data terms](https://bransch.trafikverket.se/tjanster/data-kartor-och-geodatatjanster/) and the combined database credits [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) under ODbL 1.0.

## Coverage

The import queried a radius of 6,100 m around the atlas center, including a 350 m buffer for differences between the local map projection and ground distances. It returned 3,251 width records and 708 lane-count records. One NVDB record can overlap multiple OSM ways or just part of one.

| Pavement width source | Atlas ways | Share of atlas road length |
| --- | ---: | ---: |
| NVDB | 1,875 | 15.1% |
| OSM width tag | 673 | 2.9% |
| Simulator estimate | 13,032 | 82.0% |

These figures count each way once, before corner rounding. NVDB covers 64.8% of the default itinerary by length. The overlay supplies 51 missing one-way lane counts. Existing explicit lane counts take precedence.

## Interpretation

The importer projects OSM points to SWEREF 99 TM and samples every road at intervals of at most 5 m. Candidates must be within 4 m and within 20 degrees of parallel. Conflicting values within 1 m of the nearest match cancel that sample. One value must cover at least 8 m and 80% of a way. Matching is geometric and can still confuse stacked roads. Only single-direction ordinary lane or ramp records can fill a missing one-way count.

NVDB Bredd is a roadway width, sometimes a minimum or a design value. It can include shoulders or parking. The renderer and pavement checks use it only if the modeled lanes fit with the ego centered and there is at most one extra lane of space on either side. A valid OSM width is the next choice. The planner retains 3.4 m lane spacing and the existing lane-based travel limits. A wider paved shoulder does not add a passing lane. Fixed lane spacing and the original corner patches remain approximations.

## Rebuild

Run these commands from the Journey root. Install optional tools with `python -m pip install -e ".[atlas]"`, `npm ci` and `npx playwright install chromium`. Keep raw sources and private credentials under the ignored `.tools/` directory. Run `python -m unittest discover -s atlas-tests -p "test_stockholm*.py"` to check geometry and width matching offline.

Use the [Stockholm OSM extract](https://download.bbbike.org/osm/bbbike/Stockholm/) and preserve its date and digest when rebuilding. A newer extract can change the road graph and the replay version. The shipped atlas needs no rebuild.
The committed `src/features/planner/atlas/city/roads.json` contains OSM widths. The NVDB overlay lives alongside it in `nvdb.json`. If regenerating that file, first run the existing city builder with the original Stockholm extract.

```sh
python -m scripts.stockholm_city .tools/city.osm.pbf --roads-only
```

For the first NVDB download put a personal [API key](https://data.trafikverket.se/oauth2/Account/register) in .tools/trafikverket.key and run the following command.

```sh
python scripts/stockholm_nvdb.py --download
```

The two raw responses are cached in .tools/nvdb. Both the key and cache are ignored by Git. Move the cache aside before requesting a fresh snapshot or changing the map bounds. To reproduce the overlay offline from the cache, omit --download. The city test checks the overlay's atlas digest so that reordering OSM ways requires regeneration.

## Lane and pavement transitions

Every shared OSM node has one pavement radius. Changes spread along connected roads, including short links, and ease into the adjoining widths. A grade-separated crossing without a shared node does not transfer width. The canvas draws the same tapered discs used for the vehicle footprint check. Routing retains the original OSM nodes.

[Trafikverket's lane numbering](https://bransch.trafikverket.se/contentassets/50e12058cb4747ea9809b2ffa8c3dbe2/viktiga-begrepp-att-kanna-till-for-pms-systemen_justerad_pdf_2024-07-03.pdf) starts at K1 on the right and distinguishes ramp lanes. For one-way through roads, Journey matches continuations using heading, class and name. It keeps K1 and the other through lanes in order and opens or closes the extra lane on the left. This is a simulator assumption where lane connections are missing. A ramp branch is handled separately at a fork. Both the planner and the divider lines use a cubic transition extending 18 m on each side of the change. Junction rounding, ramp handoffs and curvature corrections can move the planner reference locally.

After updating either atlas data file, run the turn audit from the repository root to regenerate the corner patches and restrictions.

```sh
node scripts/stockholm-corners.mjs
```

Then regenerate the transparent road tiles from the updated pavement and corner geometry. Run this from the repository root with Playwright Chromium installed.

```sh
node scripts/stockholm-roads.mjs
```

For optional visual layers, run the local crop builder before the wider city builder. Repeat the two OSM commands with `--vectors` for the detailed vector overlays.

```sh
python -m scripts.stockholm_map .tools/city.osm.pbf --rgb .tools/stockholm-rgb.npy
python -m scripts.stockholm_city .tools/city.osm.pbf --scenery-only
python -m scripts.stockholm_scenery
```

Review changed assets, verify the atlas and dictionary digests in `src/replayVersion.json`, then run the test suite. Run `python -m native.build` after changing road data to rebuild the [native graph](training.md). Use `--wasm` to refresh the offline viewer as well. The graph hash identifies the directed edge numbering used by itineraries and continuous recordings.
