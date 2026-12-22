# NeuroGenesis · What is holding back the 3D ecology?

**Engineering and behavior audit · 22 December 2026 UTC**

**First fix the measurement and change how organisms sense nearby objects.** The current world supports sustained reproduction and real adaptation. It also rewards a short behavioral sequence that largely bypasses the rest of the nervous system. A creature can attempt to move, try to eat immediately afterward, and repeat. More hidden neurons alone would do little to change the problem it has to solve.

I evaluated the project against a self-sustaining ecology in which better perception, learning and behavior help organisms leave descendants. I treated population, turnover, genetic ancestry and individual reproductive success as separate outcomes. None by itself establishes intelligence or open-ended evolution.

| Priority | Change | Reason |
| --- | --- | --- |
| 1 | Retire the intelligence labels and bind history to a specific checkpoint | A controller that ate nothing beat the evolved brains on action effectiveness. The CLI accepted metrics from a different world. |
| 2 | Keep the 170° field. Redesign near-field sensing and action feedback | Organisms chose Eat on only 25.4% of decisions with a reachable meal. One direct motor-feedback pathway accounts for much of their performance. |
| 3 | Replace generation-first champion selection | Selected genomes lost share in 12 of 16 fresh competitions. |
| 4 | Expose reproductive readiness and separate initiation from delivery | 91.1% of attempts failed the age or energy requirement. A blocked birth can consume the entire investment. |
| 5 | Remove automatic color-based energy transfer from the default world | It couples distant encounters and had little aggregate effect in the checkpoint comparison. |
| 6 | Defer bigger recurrent brains and extra learning machinery | Hebbian updates helped. The ecological advantage of persistent hidden activity was small and inconsistent. |

## 1. The measures can reward a failing policy

The [dashboard](../../../web-client/src/features/cockpit/tabs.tsx#L108-L115) calls two statistics “Intelligence.” The [action calculation](../../../metrics/src/intervals.rs#L105-L138) divides successful contingent actions by total actions. An unobstructed forward move counts just as much as a meal. Movement supplied **86.0%** of the successes in a census of 11,682,435 decisions. The live census counts every observed decision. The dashboard pools lifetimes of descendants that died in each reporting interval.

I ran a deliberately blind controller that chooses Forward with probability one half and otherwise turns uniformly among four directions. From identical 10,000-turn checkpoints, both policies got 600 turns and fresh partial ledgers. The normal scoring code gave the blind policy a higher score in **all four worlds**.

| Controller | Mean action effectiveness | Living at end, summed | Successful births, summed |
| --- | ---: | ---: | ---: |
| Evolved | 0.192 | 9,763 | 36,198 |
| Move or turn only | **0.333** | **131** | 63 |

The blind controllers ate nothing and initiated no pregnancies. All 63 births came from gestations already underway. The four checkpoints started with 9,756 organisms in total.

**Change the reporting layer.** Keep movement success as a motor diagnostic. Report plant intake per time alive, attacks per reachable opponent, kills and carrion separately, and successful births with offspring survival at a fixed age. The current “prey” counter includes scavenging, which supplied 16.6% of prey meals in the census. The choice of label affects human evaluation and experiment selection. The simulation itself selects through reproduction.

[MI(s,a)](../../../metrics/src/ledger.rs#L285-L292) uses the first food-positive sector in a fixed order. At least two sectors signaled food on 72.2% of decisions. [Learning slope](../../../metrics/src/ledger.rs#L193-L205) describes age versus success on a changing mix of moves, eating and attacks. Rename these “food-sector/action association” and “success trend with age.” Estimate the benefit of learning by freezing updates in matched cohorts.

### A reproducible file-integrity bug

The [CLI](../../../cli/src/main.rs#L210-L272) and [server](../../../sim-server/src/main.rs#L123-L146) compare turns. The [recorder](../../../views/src/lib.rs#L37-L49) carries no identity for the exact simulation state. Reusing a destination with `--no-metrics` left its old metrics in place. I confirmed that the resulting world bytes belonged to seed 103 and the metrics bytes to seed 137. The CLI reported 100 live organisms from seed 103 with seed 137's plant rate and `partial=false`. The same issue reproduced using the two 10,000-turn checkpoints for seeds 7 and 17.

To reproduce locally, choose a fresh directory under `artifacts/` as below. The final two commands intentionally reuse a disposable output name.

```sh
D=$(mktemp -d artifacts/checkpoint-demo.XXXXXX)
CLI=./target/release/cli
for seed in 103 137; do
  "$CLI" new --seed "$seed" --scale 20,250 --threads 2 --report-every 100 --out "$D/start-$seed.bin"
  "$CLI" run-to 600 --in "$D/start-$seed.bin" --out "$D/real-$seed.bin"
done
cp "$D/real-137.bin" "$D/fork.bin"
cp "$D/real-137.metrics" "$D/fork.metrics"
"$CLI" run-to 600 --in "$D/start-103.bin" --out "$D/fork.bin" --no-metrics
"$CLI" state --in "$D/fork.bin"
```

Bind every sidecar to a digest of the saved world, reject mismatches on both read paths and invalidate old destination metrics when writing without recording. A seed and turn alone cannot distinguish forks. Preserve deterministic simulation bytes. Publish both files through one versioned manifest if readers must always see a consistent pair.

## 2. The main ecological bottleneck is the gap between seeing and acting

[Vision](../../../world-sim/src/sensing.rs#L125-L162) divides a spherical cap into a central cone and eight outer fields. The center has a 30° half-angle. [Grasping](../../../world-sim/src/space.rs#L289-L311) uses 45° and a range of 1.45 units. The [contact bit](../../../world-sim/src/sensing.rs#L93-L109) checks a one-unit movement, including hazards. The animal receives color and shape blended with distance and opacity. Its actual stride changes with motor strength.

The result is a difficult ambiguity at the moment of feeding. When the center indicated food, **13.5%** of those decisions had food within grasp. Conversely, **29.7%** of reachable meals lacked a central food signal. These are engine visibility flags measured before motion, so a target may still escape or be taken. They are richer than the raw neural inputs.

| Command | Attempts | Successful events | Success rate |
| --- | ---: | ---: | ---: |
| Forward | 2,437,745 | 1,890,111 safe moves | 77.5% |
| Eat | 2,434,176 | 162,797 meals | 6.7% |
| Attack | 1,463,260 | 67,046 damaging hits | 4.6% |
| Reproduce | 890,604 | 77,832 gestations started | 8.7% |

**Give the animal physical cues.** Preserve the arc and add a continuous estimate of distance or apparent size near the mouth, plus information about what blocked movement. Let the brain choose to eat, retreat or attack. As a diagnostic, forcing Eat whenever a meal was truly reachable before movement increased births per entrant by 46.8%. This gave the controller privileged information. It estimates the opportunity in that decision. Simply overriding Eat when central green exceeded 0.54 reduced births by 74.5%. A green target can still be too far away.

### The most useful memory is a single command

[The two feedback inputs](../../../world-sim/src/sensing.rs#L76-L84) encode the selected Forward and Eat commands. They fire even if those actions failed. At turn 10,000, **6,989 of 9,756** living organisms had a positive direct connection from previous Forward to Eat. In separate 250-turn observations, 84.5% of successful Eat commands followed a Forward attempt. An Eat immediately after a blocked attempt succeeded 21.4% of the time, versus 7.7% after displacement.

In another matched comparison, suppressing only the previous Forward input cut deliveries by **44.1%**. Suppressing only the previous Eat input changed them by **−0.2%**. Silencing just the direct previous-Forward-to-Eat edge cut deliveries by 41.0%. Changing the two inputs to signal success alone cost 16.9%.

Preserve the attempted action and separately expose realized movement, contact and interaction outcome. Then compare a general previous-action representation with the two hand-picked bits. That comparison should include evolution from birth and transfer to changed food layouts. A reliance on a convenient input in an already evolved brain does not establish that the input prevents adaptation.

## 3. Replace “Save champions” with evaluated founders

The [client comparator](../../../web-client/src/features/sim/founders.ts#L22-L64) favors generation, then the number of gestations initiated, then meals, energy and age. A newly born individual can outrank a prolific parent on generation alone. [Organism reproduction counters](../../../world-sim/src/turn/reproduction.rs#L110-L125) advance before a child exists.

I ran the actual TypeScript selector with an empty saved pool on each 10,000-turn stock. Of its 128 choices, **77 had never initiated a gestation** and **55 had never eaten**. All 32 picks in each source came from one founding lineage. Ancestry alone says little about behavioral diversity.

I mixed 16 selected genomes with 16 random, distinct, unselected genomes from the same stock in each of four new habitats per source. Both groups reproduced and mutated normally. After 1,000 turns the selected group lost share in 12 of 16 contests.

| Source seed | Mean starting share | Mean share of living descendants | Contests gaining share |
| --- | ---: | ---: | ---: |
| 7 | 49.6% | 42.9% | 1 / 4 |
| 17 | 49.6% | 36.3% | 1 / 4 |
| 27 | 49.6% | 30.7% | 0 / 4 |
| 37 | 49.6% | 47.9% | 2 / 4 |
| **Equal-weight mean** | **49.6%** | **39.4%** | **4 / 16** |

Rename the current feature “Save founders” and offer direct selection. Reserve “champion” for a genome that wins repeated comparisons across fresh habitats. Include successful deliveries, young surviving to a fixed age and performance in less familiar food layouts. Store representatives of different feeding or hunting strategies. Keep this evaluative layer outside normal births and deaths.

## 4. Reduce wasted reproductive effort, preserve deliberate predation

The brain has energy and health inputs but no explicit maturity or reproductive readiness cue. Of 890,604 sampled Reproduce actions, 245,364 were immature and another 566,119 were mature but underfunded. Masking the action in only these two cases increased deliveries per treated newborn by **6.9%**, positive in every source. Suppressing gestation when the rear site was already occupied helped by **4.5%** in the separate first screen.

[Starting a gestation](../../../world-sim/src/turn/reproduction.rs#L92-L125) spends its full investment. [Completion](../../../world-sim/src/turn/reproduction.rs#L148-L185) checks one point behind the parent. The census recorded 4,955 blocked deliveries, losing 943,100 energy units. Another 919 parents died before delivery. In total, failed investments equaled **9.9% of plant energy acquired**. Counts at the two ends of the observation window include different in-flight pregnancies.

**Try readiness first.** Compare a maturity and funding input with masking impossible choices. Let parents sense rear clearance before committing. Keep risk when a previously clear site fills. Record starts, blocked deliveries, parental deaths and child survival separately.

One [gestation gene](../../../types/src/lib.rs#L317-L320) sets the waiting time and transfer amount. It also sets [maximum health](../../../world-sim/src/spawn/organisms.rs#L91-L105), [metabolic cost](../../../world-sim/src/metabolism.rs#L33-L50) and [combat power](../../../world-sim/src/turn/commit.rs#L217-L245), while the collision radius stays fixed. In the census, 51.0% of births were immediate. In 9.7% of births, a gestation mutation gave the child a maximum health above (5,279 births) or below (1,715 births) its parent's investment. Starting energy still came from the parent. Separate maturation, parental investment and body size in small experiments before adding more body traits.

### What happens when everyone uses the same rule?

These are the pooled outcomes of 1,200 additional turns per 10,000-turn stock. Each branch starts from the same saved world with mutation still enabled. Counts cover those additional turns only.

| Intervention | Living at end | Births | Kills | Plants eaten |
| --- | ---: | ---: | ---: | ---: |
| Unmodified | 9,908 | 71,962 | 37,423 | 155,354 |
| Mask unavailable reproduction | 9,861 | 75,643 | 40,437 | 157,520 |
| Route Eat and Attack by target | 6,817 | 60,977 | 43,812 | 146,160 |
| Disable hue transfers | 9,889 | 73,790 | 38,138 | 155,587 |
| Freeze subsequent weight updates | 9,934 | 71,990 | 36,112 | 149,317 |
| Choose actions uniformly | 4,219 | 28,896 | 10,037 | 65,224 |

**Keep Eat and Attack separate.** Automatically using whichever verb fits the target raised births per carrier by 29.0% in the mixed population. Converting only Eat against an animal into Attack gave 23.5%. The global rule reduced ending population by 31.2% and births by 15.3% while increasing kills by 17.1%. The intervention kept both existing neural outputs and rerouted their effects when interactions resolved. Retraining a smaller output layer is a separate question. More births under the readiness mask also coincided with more deaths, so use survival and turnover as separate checks.

## 5. Remove passive hue transfers from the default ecology

[Automatic social transfer](../../../world-sim/src/turn/commit.rs#L108-L152) moves energy every turn according to the sine of neighboring body-color differences. The receiver needs no action. If a debtor cannot pay, every recipient's gain is multiplied by the same world-wide ratio. This lets an unrelated group affect a local encounter.

The mechanism redistributed about 780,000 energy units, equal to 6.3% of acquired plant energy. It is active. Switching it off changed total ending population by −0.2% and plants eaten by +0.15%. Individual stocks moved in both directions. This short comparison cannot establish long-run neutrality or unchanged diversity. Keep visible coloration. If resource exchange is a research goal, compare a local, explicitly initiated interaction against the simpler baseline.

## 6. Keep plasticity, defer additional brain machinery

I changed one property at a time for assigned newborns. The outcome is offspring delivered per assigned newborn over its first 400 turns, including zero for entrants that die before reproducing. The table shows the pooled change from untreated newborns in the same worlds. Ranges are the minimum and maximum of the four source-specific changes.

| Disabled or changed feature | Pooled change | Range across sources |
| --- | ---: | ---: |
| Entire policy replaced by random actions | −57.4% | −62.4% to −48.2% |
| Both previous-command inputs | −48.1% | −58.1% to −39.7% |
| Center of vision | −40.3% | −52.7% to −13.9% |
| All visual inputs | −40.0% | −53.5% to −13.2% |
| Hebbian weight term only, retaining decay and pruning | −21.7% | −27.9% to −14.7% |
| All runtime weight changes | −18.2% | −24.2% to −11.7% |
| Rotate peripheral directions by 180° | −6.3% | −18.1% to +0.6% |
| Fix stride and turn amplitude | −5.6% | −8.0% to −3.6% |
| All eight outer visual fields | −2.1% | −9.8% to +11.4% |
| Reset hidden state before every decision | −1.3% | −5.6% to +4.1% |
| Remove previous hidden activations while retaining leaky state | −0.5% | −4.6% to +2.4% |

The [Hebbian update](../../../brain/src/plasticity.rs#L338-L358) is valuable for the controllers observed here. Freezing previously evolved adults preserves their existing weights, and an entire world can compensate through lower competition. A newborn competing against untreated peers tests a different effect. Neither result alone establishes that these organisms can learn arbitrary new tasks.

Only **32 of 9,756** living brains had an explicit hidden cycle on a nonzero path from a sensor to an action. [Leaky integration](../../../brain/src/evaluation.rs#L54-L85) still provides state without cycles. Median hidden update rates were 0.963–0.968, retaining about 3–4% of the previous internal value each step. This is close to the time constant used when [splitting a direct sensory-to-action edge](../../../brain/src/genome/topology.rs#L114-L135). Test a habitat where a cue predicts a delayed opportunity and measure the benefit of history before spending effort on larger networks. Keep the full peripheral arc. Its value differed across populations.

## What changes when evolution starts with different rules?

I repeated four single-rule changes from identical turn-zero worlds on seeds 103, 137, 179 and 211. These are 3,000-turn discovery runs. The population column averages the final 400 turns of each world, then the four seeds. Percentage changes compare pooled totals over the entire run with the unmodified baseline.

| Rule from turn zero | Mean living late in run | Births | Plants eaten | Kills |
| --- | ---: | ---: | ---: | ---: |
| Unmodified | 1,944 | baseline | baseline | baseline |
| Silence both previous-command inputs | 1,936 | −8.8% | −7.3% | −14.2% |
| Mask unavailable reproduction | 2,190 | +25.8% | +10.9% | +31.3% |
| Disable passive hue transfer | 2,145 | +22.7% | +8.9% | +28.2% |
| Route either interaction by target | 1,258 | +1.9% | +0.5% | +58.6% |

The distinction matters. Previous-command inputs are critical to these evolved strategies. Populations starting without those signals found alternatives, with two seeds producing more births and two producing fewer. The unused inputs still occupied space and cost energy. Removing them from the genome layout would be a different experiment.

Both the readiness mask and disabling hue transfer increased births in all four fresh seeds. Each also increased kills and reduced the average number of surviving founder lineages. A founding lineage is just ancestry, so that decline cannot establish lower behavioral diversity. Check differences in feeding, hunting and movement patterns before adopting either change permanently. The combined interaction rule lowered late population in all four fresh seeds.

## Decision sequence

1. **Make comparisons trustworthy.** Enforce checkpoint identity. Relabel the dashboard. Save explicit founders and record delivered, surviving offspring. Re-run the blind controller and random-founder controls before claiming any improvement.
2. **Simplify one rule at a time.** Run the hue-free baseline separately from the readiness experiment. Keep the 3D habitat, plant regrowth, explicit predation, mutation and permanent extinction.
3. **Redesign feedback.** Give organisms graded near-field evidence and separate attempted from realized actions. Measure the ability to take reachable meals, net intake and survival under held-out habitat seeds. Use a delayed cue to check whether temporal state helps.
4. **Only then revisit brain capacity.** Compare each candidate with its plasticity frozen, its history cleared and its observations shuffled. Require gains across independent populations and changed food layouts. Keep these checks outside the live ecology.

The [research brief](../../BRIEF.md) and [research workflow](../../README.md) still describe text tasks, a hex world and removed commands. Add a current 3D objective and link the historical material as prior work. The [active CLI guide](../../../docs/cli.md) describes the actual file and sweep interface.

## Evidence and limits

- **Workspace.** Local `codex/continuous-3d` working tree based on `0aebc7c`. The source hashes matched the 3D port run. The 40³ configuration uses 2,000 founders. All five original checkpoint pairs were preserved. The 30,000-turn seed 7 world was a follow-up on the same population and is excluded from the independent four-stock summaries. Disabling the Hebbian term in that follow-up also reduced deliveries by 22.0%.
- **Observation.** I forked seeds 7, 17, 27 and 37 at turn 10,000 for 1,200 more turns per branch. The detailed sequence analysis used 250-turn clips and discarded the first tick. An interaction opportunity is a reachable target before movement. A successful Eat is an actual meal. A damaging hit need not kill. A delivery requires a child ID.
- **Individual interventions.** I assigned newborns deterministically by a separate mixed hash of ID and trial salt. Existing adults kept their controllers. Offspring got independent assignments. The first 800 turns supplied entrants. Every entrant had 400 turns of follow-up, even if it died early. The three mixed comparisons covered 186,175, 137,602 and 91,424 entrants, respectively. Each had its own untreated controls. The feature screen used four salts per source with 52% intact and sixteen 3% groups. The design comparison used three salts, 55% intact and nine 5% groups. The feedback comparison used two salts, 58% intact and six 7% groups. The trials estimate advantages among peers sharing the same altered environment. Effects cannot be added together.
- **Measurement controls.** The fresh CLI sweep compared runtime plasticity on and off. Plant rates were 0.01397 versus 0.01345 per action, while action effectiveness was 0.197 versus 0.206. This illustrates the disagreement between the measures. The live-controller interventions used an isolated CLI build with counters. Each build reproduced a 250-turn unmodified fork byte for byte for both world and metrics. Repeated intervention pilots also matched. The champion selection check ran the production TypeScript selector and used the HTTP server to seed the contest worlds.
- **Scope.** These are exploratory effects in four evolved source populations and four additional early runs per rule. Siblings share ancestry and interact. The 415,201 entrants share only four source histories. The results show immediate dependencies and short-run ecological trade-offs. They cannot establish long-run open-endedness. The viewer assessment covered source, selection and reported data. It did not include a visual usability study.
- **Local artifacts.** [Diagnostic plan and reproduction notes](../../../artifacts/research/runs/diagnostics/continuous-3d-audit/README.md), [measurements](../../../artifacts/research/runs/diagnostics/continuous-3d-audit/rollup.json) and [illustrated report](../../../artifacts/research/runs/diagnostics/continuous-3d-audit/NeuroGenesis-3D-audit.pdf) live in the ignored run directory. All counterfactual code was confined to that directory.
