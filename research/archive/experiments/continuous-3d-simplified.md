# Vision and interaction cones in the continuous 3D ecology

Exploratory diagnostic, 22 December 2026 UTC. The [original engineering audit](../reports/continuous-3d-audit.md) describes the earlier build. These runs use the simplified ecology, immediate splits, initially disabled recurrence and the new scorecard.

## Design recommendation

Use **170° vision and 60° for both Eat and Attack** when the aim is to require alignment with the central visual sector. The checked-in comparison baseline remains 170° and 90°. All widths in this report are full angles.

The fraction of the forward hemisphere covered by a circular cone of half-angle α is 1 − cos(α). A visual half-angle of 85° sees 91.3% of that hemisphere. The central sector spans ±30°. A 60° interaction cone fits it exactly and covers 13.4% of the hemisphere. A 90° cone covers 29.3% and accepts targets in parts of the eight peripheral sectors. Both settings use the same 1.45-unit reach. Alignment alone does not guarantee a meal. Distance, obstructions, motion and other organisms' actions matter.

## Observations

Every run began with 2,000 independently sampled founders in a periodic cube of side 40. Recurrence started off with a 1% initial mutation rate. Each row is the arithmetic mean across four seeds. Meal rates are per 1,000 organism turns. Survival measures the fraction of births still alive at age 100 among cohorts that reached the follow-up date. Live descendants are counted at the final turn.

First I ran all nine combinations of field widths on seeds 7, 17, 27 and 37. These summaries include turns 1–3,000.

| Vision | Eat and Attack | Plants | Direct prey | Carrion | Survival | Live descendants |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 130° | 60° | 11.06 | 0.89 | 0.63 | 83.03% | 2,308.50 |
| 130° | 75° | 11.67 | 2.15 | 0.63 | 72.08% | 2,122.75 |
| 130° | 90° | 12.27 | 3.32 | 0.62 | 63.77% | 1,942.25 |
| 170° | 60° | 10.99 | 1.18 | 0.67 | 80.67% | 2,465.75 |
| 170° | 75° | 11.44 | 2.01 | 0.76 | 71.93% | 2,243.00 |
| 170° | 90° | 12.25 | 3.22 | 0.71 | 63.48% | 2,009.50 |
| 180° | 60° | 11.06 | 1.06 | 0.61 | 82.07% | 2,215.75 |
| 180° | 75° | 11.87 | 2.32 | 0.67 | 71.22% | 2,089.50 |
| 180° | 90° | 12.37 | 3.16 | 0.75 | 63.41% | 1,932.50 |

Then I held vision at 170° and used seeds 103, 137, 179 and 211. The scorecard pools turns 5,401–6,000. The random control replaces action selection from the start. It allows population density and ancestry to diverge.

| Controller | Eat and Attack | Plants | Direct prey | Carrion | Survival | Live descendants |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Evolved | 60° | 11.89 | 2.50 | 1.28 | 65.29% | 2,350.25 |
| Random | 60° | 10.66 | 0.24 | 0.96 | 86.63% | 420.50 |
| Evolved | 75° | 12.66 | 3.36 | 0.85 | 64.21% | 2,269.75 |
| Random | 75° | 10.96 | 0.71 | 1.12 | 80.41% | 1,092.75 |
| Evolved | 90° | 13.02 | 4.68 | 0.90 | 52.66% | 2,391.75 |
| Random | 90° | 11.79 | 1.15 | 1.15 | 75.91% | 1,352.25 |

Wider interaction cones supported more predation and lower early survival on average. At 60° the late average direct prey rate remained above the random control. The comparison mixes action choice with changes to encounter rates and ecology. Four seeds per stage cannot establish a universal optimum or isolate learned aiming. The 170° recommendation follows the intended near-hemispherical geometry. The full-width comparison showed little systematic effect of visual width on these aggregate rates.

## Reproduce

Run from the repository root with the release CLI. Raw JSON and logs stay in the ignored diagnostic directory.

```sh
D=artifacts/research/runs/diagnostics/continuous-3d-simplified
cargo run -p cli --release -- ecology --grid vision_fov_deg=130,170,180 interaction_fov_deg=60,75,90 \
  --seeds 7,17,27,37 --to 3000 --baseline vision_fov_deg=170,interaction_fov_deg=90 \
  --report-every 3000 --threads 2 --jobs 3 --out-dir "$D/apertures"
cargo run -p cli --release -- ecology --grid interaction_fov_deg=60,75,90 force_random_actions=false,true \
  --seeds 103,137,179,211 --to 6000 --baseline interaction_fov_deg=90,force_random_actions=false \
  --report-every 200 --threads 2 --jobs 3 --out-dir "$D/validation"
```
