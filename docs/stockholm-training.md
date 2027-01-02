> Historical experiment with a retired discrete task. Results apply to the revision linked below. See [current training](training.md) and [Phase 12 results](phase12.md) for Journey-v0.

# Training across Stockholm

Stockholm-v1 was a native route-following experiment on the [bundled atlas](stockholm-nvdb.md). A turn-aware shortest path or a seeded walk supplied the route. The policy controlled speed and lane choice. The separate offline viewer checked 40 values per tick against JavaScript and WebAssembly. The current [Journey-v0 format](frenet.md#file-formats) uses 56 values.

## Historical setup

The [original instructions and source for fbf039970f4225a0bb81fa8a4d67176f2fb3a943](https://github.com/BenGravell/journey/blob/fbf039970f4225a0bb81fa8a4d67176f2fb3a943/docs/stockholm-training.md) use the simulator and dependencies from that revision. For current commands see [Journey-v0 training](training.md).

## Map and dynamics

The Phase 10 build exported 63,695 nodes, 15,580 ways, 110,509 directed segments and 130,294 legal successor links from the 11.5 km diameter Stockholm atlas. It uses the OSM graph and NVDB-enriched lane counts, removes immediate reversals and blocked corner triples, and keeps grade-separated crossings disconnected. See [data credits and terms](stockholm-nvdb.md). The audit validated link endpoints, then reset and stepped every directed start, including 4,046 without an onward turn. The eight held-out start edges were chosen in different angular sectors beyond 2.5 km from the atlas center and paired with traffic seeds 1001–1008. Training may traverse those roads. This tests unseen starting scenarios, not geographic generalization.

Seeded trips target 650 m or the end of the available walk, with a 600-tick cap at 10 Hz. The ordinary sampler retries short starts. The curriculum shuffles all non-held-out starts once, allowing 32 ticks per start before switching each slot to longer trips. Real arrivals and collisions end episodes. Caps are bootstrapped truncations. The second stage continues from the first stage's weights and optimizer.

Eight cars follow the same route with IDM speed control, scheduled lane changes, merge behavior at lane drops and reactions to the ego. Passing depends on route-relative separation. Pedestrians, cyclists and cross traffic occupy timed windows at graph nodes. Speed targets are road-class approximations. This model omits free steering, physical body rotation through curves, independent crossing trajectories, explicit roundabout priority and real signals. Vehicles on a long route can drive out of view. There is no continuous traffic replenishment.

The ten actions combine lane 0 or 1 with acceleration −6, −2, 0, 1.5 or 3 m/s². Unavailable second-lane requests return toward lane 0 and incur a penalty. The 40 floats encode speed, lateral position, road target, passing availability, remaining distance, elapsed fraction, nearest active hazard distance/type, road features 20 and 40 m ahead, and eight triples of relative distance, speed and lane. Reward combines progress, overspeed, acceleration, lane motion, unavailable requests and ±100 for arrival or collision. Contacts 1–3 identify pedestrian, cyclist and cross traffic occupancy. Codes 4–11 identify cars.

## Matched CPU results

Intel Core i5-11300H, Windows, CPU PyTorch 2.16, SB3 2.9.2, GCC x86 auto AVX-512. Each row gives the median and range across training seeds 23, 41 and 67. The standard runs used four threads, 64 steps/world per rollout, four epochs and a minibatch of 1,024. Each ran 65,536 transitions and 256 measured optimizer steps. Collision totals pool four Freeway or eight Stockholm starts per seed.

| Task | Learner | Worlds | Steps/s median [range] | Collisions | Median progress m |
|---|---|---:|---:|---:|---:|
| Freeway | PPO | 16 | 11,934 [10,799–13,232] | 1/12 | 85.7 |
| Freeway | SPO | 16 | 12,390 [11,528–12,804] | 3/12 | 96.0 |
| Freeway | PPO | 128 | 25,184 [22,823–26,767] | 2/12 | 84.0 |
| Freeway | SPO | 128 | 25,050 [23,085–25,834] | 1/12 | 91.0 |
| Stockholm | PPO | 16 | 11,279 [11,088–12,412] | 11/24 | 43.5 |
| Stockholm | SPO | 16 | 12,102 [11,051–12,727] | 24/24 | 52.2 |
| Stockholm | PPO | 128 | 28,676 [25,175–29,465] | 22/24 | 52.2 |
| Stockholm | SPO | 128 | 27,019 [21,285–27,992] | 24/24 | 52.2 |

The [42 per-seed rows](stockholm-training.csv) include RMS acceleration, invalid requests, timeouts, arrivals, timing components and process peak MiB. Peak memory is a process high-water mark shared across sequential trials. The learner clock includes snapshots and excludes evaluation. Every quarter of training, the runner takes a checkpoint. The first qualifying time requires at least coasting progress, no extra collisions, no invalid choices and mean RMS acceleration within 1.5 m/s² above coasting. Blank times indicate no qualifying checkpoint. A transient match can regress by the final checkpoint.

At 128 worlds Stockholm PPO spent a median 71% on optimization, 20% on inference and 3.5% on native stepping and packed observations. One learner thread reached 22,211 steps/s. A minibatch of 512 reached 17,818 at equal transitions (512 updates), or 18,611 at equal updates (32,768 transitions). The raw city test measured 1.82M scalar, 1.56M AVX2 and 1.65M AVX-512 transitions/s across 128 worlds. SIMD accelerates only the IDM arithmetic. Traffic and geometry differ between tasks, and the city approximation is cheaper than the Freeway pose calculations. These results describe the discrete tasks and their learner settings.

### Full-map curriculum

One PPO run with seed 23 trained from all 110,501 non-held-out starts. The first stage took 153.9 s for 3,538,944 transitions (23,001/s). The next 1,048,576 transitions took 41.7 s (25,136/s). Combined coverage reached 110,503 unique directed segments including two held-out edges encountered en route.

| Policy | Mean progress m | Collisions / 8 | RMS acceleration m/s² |
|---|---:|---:|---:|
| Coast | 176.55 | 4 | 0 |
| Atlas pass | 80.70 | 6 | 2.67 |
| Continued trips | 166.62 | 6 | 2.19 |

The learned driver still underperforms coasting. The preview controller reached a selected 2,152 m destination over 101 segments. On the longer 394-segment trip to edge 44980, it collided after 2,511 of 7,740 m. The shorter destination was chosen along the completed prefix of that trip. Both recordings are illustrative. The table above covers all eight Phase 10 held-out starts.
