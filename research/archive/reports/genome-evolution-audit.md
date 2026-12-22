# NeuroGenesis genome and evolution audit

**22 December 2026 UTC · Continuous 3D ecology · [488012e](https://github.com/evanhu1/Neurogenesis/commit/488012e836331650c5ab24182b10cd1c7f128852)**

The current system can evolve controllers that use vision, hidden neurons and lifetime weight updates. The most productive simplification is to make a useful controller easier to inherit. When the weight operator fires, it usually edits most of the parent’s connection weights. A mutation meant to insert a neuron can also remove a working signal path. Both effects are measurable in living populations.

I treated reproductive success in the ecology, the persistence of a family, and the ability to evolve a competitive population from scratch as separate questions. Reproducing faithfully can win the first two while sacrificing the third. This is an exploratory audit of the default world. It leaves the simulator and configuration unchanged.

## Decisions

**I would make two behavioral changes first.** Protect existing paths during growth and keep a single changed weight in an ordinary weight mutation. Give mutations a separate random stream before evaluating the next round. The one-weight variant averaged 68.7% of living descendants in fresh head-to-head competition, with a wide spread across seeds. The combined simplification led in only four of eight. I would not merge every cut together.

| Priority | Recommendation | Evidence and limit |
| --- | --- | --- |
| 1 | Skip edge splits that require disabled recurrence | The replacement can be silent. Skipping these splits raised direct offspring by 41.4% among affected births, with all eight worlds higher. |
| 2 | Separate mutation randomness from food randomness | A control with ordinary mutation at zero still changed plant regrowth by turn 5. |
| 3 | Make a local weight edit the usual operation | Among births that drew this operation, keeping one changed weight raised direct offspring by 8.9% across the eight source worlds. It led in six of eight fresh competitions but reduced survival to age 100. |
| 4 | Move the 17 mutation probabilities to shared settings | The most consequential one stayed within 0.000002 of its starting value in every living organism at turn 10,000. Other rates moved. The family comparisons show a possible cost to resetting them. |
| 5 | Keep lifetime weight updates and simplify their controls | Disabling updates cost 18.5% of direct offspring. Replacing five evolved settings and the age boundary with defaults changed the mean by +0.6%. |
| 6 | Derive counts from the genome and simplify link sampling | The stored counts duplicate vector lengths. A single link addition scans every eligible pair even in sparse brains. |

## A mutation can erase the signal it was meant to extend

A [split](../../../brain/src/genome/topology.rs#L95-L110) removes one connection, inserts a hidden neuron and wires the two halves. Stronger connections are more likely to be picked. With recurrence off, [expression](../../../brain/src/expression.rs#L100-L125) omits all hidden-to-hidden connections. Consider an otherwise functional circuit.

| Before | After splitting the second connection | Expressed this turn |
| --- | --- | --- |
| Sensor → hidden A → Eat | Sensor → hidden A → hidden B → Eat | Sensor → hidden A, and hidden B → Eat |

Hidden B can still supply a bias. The sensor's signal no longer reaches Eat along this route. With recurrence on, [hidden-to-hidden links](../../../brain/src/evaluation.rs#L46-L80) read the previous tick, so a split can add a delay. Even a direct sensor-to-action split introduces a nonlinearity and need not preserve the old output exactly.

I followed **79,309 unmodified births** over 600 turns after the eight turn-10,000 checkpoints. Of 7,813 successful splits, 3,909 occurred with recurrence off. **1,556 of those 3,909 (39.8%)** touched a hidden neuron. That affected 2.0% of all births. In **968 (24.8%)** the removed edge lay on an expressed sensor-to-action route immediately before the split. The affected route can be one of several.

In a separate randomized birth comparison, skipping a hidden-touching split with recurrence off raised direct offspring from **0.724 to 1.023** among those births, a 41.4% gain in the mean with all eight worlds positive. There were 533 skipped and 1,675 ordinary cases. Restricting this to verified path cuts gave 0.622 to 0.990, with seven of eight worlds positive and only 348 skipped cases. **Skipping all splits** changed the mean by just +0.3%.

**Do next.** While recurrence is off, allow a split only on an expressed sensor-to-action connection. Skip a proposed ineligible split without removing anything. Do not silently spend the same mutation on another connection. The measured intervention skipped hidden-touching splits. Excluding dormant previous-action inputs as well is an additional design choice.

### What the hidden neurons are doing

| Turn | Living | Hidden neurons | No path to an action | On a sensor-to-action path | Recurrence on |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 16,000 | 0 | — | — | 0% |
| 1,000 | 13,065 | 6,010 | 7.0% | 83.3% | 3.6% |
| 4,000 | 16,284 | 27,520 | 23.9% | 59.4% | 24.9% |
| 10,000 | 19,128 | 52,750 | 28.5% | 58.4% | 43.3% |

At turn 10,000, 15,030 hidden neurons had no directed path to any action. Another 6,927 could reach actions without a sensor path and could still contribute biases. These are graph properties of living brains after expression and pruning. They cannot attribute all disconnected neurons to splitting. Link deletion and the feedback switch can also leave disconnected circuitry.

The 15,030 neurons account for only **0.67%** of aggregate [baseline metabolic units](../../../world-sim/src/metabolism.rs#L30-L43) before the low-energy multiplier. I would fix mutation first and leave dormant DNA intact. Already at turn zero, 7,554 of 160,000 links begin dormant because the two previous-action inputs are off. Some connections become useful if recurrence turns on. A new penalty or compulsory graph cleanup could remove this possibility.

## How much of the parent survives a mutation?

The [default configuration](../../../config/seed_genome.toml#L18-L38) gives the weight operation a 50% probability. Once it fires, [each link](../../../brain/src/genome/mod.rs#L75-L79) has an 80% chance of being selected, with at least one attempt if the brain has links. For a brain with L links, the expected number targeted per event before clamping is `0.8 × L + 0.2^L` when L is positive. At the default event probability, a ten-link parent can expect roughly four attempts per birth from this operator alone, rising to sixteen at 40 links. Growing a brain makes it harder to transmit unchanged. The [operator](../../../brain/src/genome/scalar.rs#L3-L19) usually scales a weight and resamples it on one attempt in ten.

In the unmodified birth census, the operation fired 39,397 times. It changed **400,410 of 520,016** weights in those events, or **77.0%** after clamping and rounding. That is 10.2 changed weights per fired event. In **48.9% of all births**, at least half of the available weights changed at this stage. The motor-bias operation also changed 6.3 of eight biases per event. It shares a rate setting with hidden biases but gets a separate draw.

### Randomized newborns in eight established worlds

Each contrast below compares direct children produced during the first 400 turns, counting all assigned newborns, including those that died early. Each source world has equal weight. A conditional row selects births where the ordinary mutation was drawn before the intervention. Rows use different subsets and their percentages cannot be added.

| Change at birth | Ordinary | Changed | Relative change | Worlds higher |
| --- | ---: | ---: | ---: | ---: |
| Keep one changed weight, all assigned births | 0.918 | 0.975 | +6.2% | 8/8 |
| Keep one changed weight, operation drawn | 0.878 | 0.956 | +8.9% | 8/8 |
| Skip weight edit, operation drawn | 0.878 | 0.974 | +11.0% | 8/8 |
| Keep one motor bias change, operation drawn | 0.895 | 0.937 | +4.7% | 5/8 |
| Skip link deletion, deletion occurred | 0.782 | 0.927 | +18.5% | 8/8 |
| Skip hidden neuron deletion, deletion occurred | 0.812 | 0.908 | +11.8% | 7/8 |
| Copy the parent's entire genome unchanged | 0.918 | 1.001 | +9.1% | 8/8 |

For the one-weight conditional comparison, 13,051 treated newborns were compared with 39,512 ordinary newborns. Survival to age 100 increased by 0.5 percentage points. The number of children born by age 300 that then survived 100 turns increased by 10.3%. The main result survives this stricter measure. Dropping each source world in turn left the direct offspring gain between 7.4% and 10.0%. The analogous range for skipping a hidden-touching split with recurrence off was 35.1% to 47.8%. These ranges show sensitivity to individual worlds. They are distinct from statistical confidence intervals.

The clone comparison explains why immediate reproductive success alone is a poor way to tune evolution. Deleting connections will often hurt a working controller. Removing deletion altogether creates a one-way pressure toward growth. Keep deletion, consider one structural operation at a time and separate how often a mutation happens from how many parameters it changes.

## Which genes earn their place?

### Move mutation probabilities out of each organism

The [genome](../../../types/src/lib.rs#L317-L408) carries 17 heritable mutation probabilities in addition to the traits they control. [Meta-mutation](../../../brain/src/genome/mutation_rates.rs#L89-L108) chooses one to three distinct settings at birth, after mutating the child. These changes affect subsequent births. **8,362 of 79,309 births (10.5%)** changed only these probabilities. Such a child can have a different future mutation distribution while getting exactly the same controller.

The weight probability starts at its upper limit, 0.5. The [bounded transform](../../../brain/src/genome/mutation_rates.rs#L139-L191) puts that value near +13.8 on the internal scale. The usual perturbation has a standard deviation of 0.12 and every edit pulls toward the starting value. Across **all 19,128 survivors** at turn 10,000, the weight probability ranged from **0.49999815 to 0.50000000**. The mean generation across worlds was 73.2. The link-addition probability ranged from 0.038 to 0.237.

For a new simplified baseline, put mutation settings in the simulation. Keep separate controls for weight edits, bias edits, structural changes and body traits. Preserve the rare toggle for recurrence, currently 1%. Test a single inherited scale factor later only if varying conditions reward different amounts of exploration. The grouping is a design proposal. The fixed-rate experiments kept the individual default values. A switch that turns off meta-mutation freezes existing probabilities and still carries all 17 fields. Actually removing the fields would simplify generation, intake, validation, reporting and the serialized genome.

### Keep learning. Simplify what evolves.

In a second experiment, only the assigned newborn's own brain changed for its lifetime. Its descendants inherited the unmodified genetic settings. These comparisons use a separate control, with a mean of 1.054 children. Changes below apply to all entrants in each arm.

| Lifetime intervention | Mean children by age 400 | Change | Worlds higher |
| --- | ---: | ---: | ---: |
| All weight updates off, including decay and pruning | 0.859 | −18.5% | 0/8 |
| Default learning settings and maturity age | 1.061 | +0.6% | 5/8 |
| No developmental pruning | 1.074 | +1.9% | 6/8 |
| No juvenile multiplier | 1.043 | −1.0% | 3/8 |
| No per-tick change limit | 1.049 | −0.5% | 5/8 |
| No hidden-to-hidden links or state carryover | 1.077 | +2.2% | 7/8 |
| No previous-action inputs | 0.975 | −7.5% | 4/8 |
| No hidden outputs | 0.860 | −18.5% | 1/8 |
| No action biases | 0.575 | −45.5% | 0/8 |
| No visual inputs | 0.509 | −51.7% | 0/8 |
| Action biases alone | 0.368 | −65.1% | 0/8 |

- **Keep the update rule.** Setting its gain to zero [also stops decay and pruning](../../../brain/src/plasticity.rs#L204-L249). This identifies the contribution of the combined update process. It does not isolate what individual organisms learned.
- **Stage the changes to learning.** Move the step limit and maturity age into shared settings first. Keep the juvenile multiplier. Leave the gain and trace retention evolvable while checking the smaller controller. Maturity now affects [learning and pruning](../../../brain/src/plasticity.rs#L254-L289). It has no role in [birth eligibility](../../../world-sim/src/turn/reproduction.rs#L6-L25). Making all six settings shared, alongside the 17 mutation probabilities, would remove 23 scalar fields per genome. The family results below argue for evaluating them separately.
- **Pruning is the first learning mechanism to reconsider.** Of 233,137 genetically expressed links, 1,833 (0.79%) had disappeared at the checkpoint. This snapshot cannot establish a lifetime pruning rate. The 10,716 other dormant links were already masked at birth. Keep a fixed step limit as a guardrail.
- **Keep hidden units and the evolvable feedback switch.** Only 23 of 19,128 living brains had a hidden cycle on a sensor-to-action path. Delayed links, leaky state and previous actions can provide memory without such a cycle. Removing previous actions was particularly costly in one world. Moving to more elaborate recurrence is hard to justify from these runs.
- **Keep the readiness signal and the action mask distinct.** Removing the input where it had outgoing links changed direct offspring by +0.1% on average, with four worlds higher. The action mask remained active. This comparison cannot justify removing the eligibility check or hiding readiness from observers.

### Consider fixing the age cap next

Only 775 of 122,908 deaths in the last 1,000 turns were classified as old age (0.63%). The [age cap](../../../world-sim/src/turn/lifecycle.rs#L28) has a [permitted mutation range](../../../brain/src/genome/mod.rs#L42-L44) from 1 to 100,000 turns without an explicit longevity cost. A shared cap of 1,000 is a reasonable follow-up experiment. Keep a cap. Rare, long-lived parents can still matter. Body mass has real costs and consequences for defense and reproduction. Vision range has a metabolic cost, and color is visible to other organisms. I would keep all three.

## Do these changes still work over generations?

### Competing families

I assigned a heritable rule at random to each new child of an adult alive at turn 10,000. Descendants kept the rule. The 48,171 families in this comparison started within the first 400 turns. Results below are living family members per starting child, measured at the indicated time since the experiment began. A family can leave no survivors. The right column counts source seeds where its mean exceeded the ordinary control at the final observation.

| Inherited rule | +400 | +1,200 | +2,400 | Higher |
| --- | ---: | ---: | ---: | ---: |
| Ordinary control | 1.051 | 0.732 | 0.355 | — |
| Fixed mutation probabilities | 1.013 | 0.703 | 0.317 | 3/8 |
| One changed weight | 1.176 | 1.376 | 1.395 | 7/8 |
| One changed motor bias | 1.053 | 0.831 | 0.561 | 5/8 |
| Skip hidden splits with feedback off | 1.014 | 0.716 | 0.421 | 4/8 |
| Fixed learning settings | 0.993 | 0.732 | 0.300 | 2/8 |
| Combined, learning settings evolvable | 1.271 | 1.799 | 1.477 | 8/8 |
| No weight edits at birth | 1.230 | 1.562 | 1.943 | 8/8 |
| Unchanged genome | 1.439 | 4.332 | 8.285 | 8/8 |
| No link deletion | 1.077 | 0.940 | 0.367 | 3/8 |
| No lifetime updates | 0.711 | 0.298 | 0.141 | 0/8 |

Local weight edits had **3.9 times** the living family members of the ordinary rule at the last observation, with seven of eight worlds higher. Exact copies did much better still. This is selection among established families in a mixed population. It is possible for a rule to win this contest by preserving what is already present. Turning mutation off would stop the search for new inherited behavior.

The combined arm above used fixed mutation probabilities, at most one realized weight and one realized motor bias per operation, and skipped splits that would require a disabled hidden link. It retained evolvable learning settings. In the first comparison, fixed learning settings alone ended 15.5% below control and fixed mutation probabilities ended 10.9% below control. These estimates are vulnerable to a few very successful families. Controls were competing against exact copies.

### Are the settings useful when every family can mutate?

I repeated the family comparison without the clone, local-edit and other structural arms. This sensitivity check reused the eight original source populations, with two new assignments per population. It covered 32,196 starting children. Its absolute levels have a different control.

| Rule | +400 | +1,200 | +2,400 | Higher at +2,400 |
| --- | ---: | ---: | ---: | ---: |
| Ordinary control | 1.091 | 1.166 | 1.181 | — |
| Fixed mutation probabilities | 1.027 | 1.065 | 1.058 | 2/8 |
| Fixed learning settings | 1.070 | 1.408 | 2.039 | 3/8 |
| Both groups fixed | 1.076 | 1.044 | 1.018 | 3/8 |
| Evolve just gain and trace retention among learning settings | 1.059 | 1.183 | 1.340 | 3/8 |
| Disable developmental pruning | 1.108 | 1.332 | 1.305 | 5/8 |
| Fixed lifespan limit | 1.094 | 1.500 | 1.901 | 4/8 |
| No extra juvenile learning | 1.051 | 0.882 | 0.612 | 2/8 |

Shared learning settings now finished 72.7% higher on average, yet they exceeded the control in only three worlds. Seeds 109 and 313 supplied most of this apparent gain. The median paired difference was −0.10 living family members per starting child. Similarly, one world accounted for most of the apparent benefit of a fixed age limit. **Do not tune to these means.** Removing the juvenile boost was weaker in six worlds at the end and seven at the middle read. Keep the boost as a shared rule for now.

Fixed mutation probabilities ended 10.4% below control, with only two worlds higher. Resetting an established family's evolved profile and preventing future changes are different interventions. The following comparison separates them.

### Freezing existing settings or resetting to defaults

I gave all groups a local weight edit and the split guard, then repeated the family comparison with two more independent assignments on the same eight source populations. This covered 31,770 starting children. A family with locked parameters retained its parent's values at the time the experiment began. Shared settings reset all families to the default values. The control still evolved both sets of parameters.

| Extra change on top of both repairs | +400 | +1,200 | +2,400 | Higher at +2,400 |
| --- | ---: | ---: | ---: | ---: |
| Local edit and split guard only | 1.083 | 1.093 | 1.066 | — |
| Lock existing mutation probabilities | 1.068 | 1.387 | 1.418 | 4/8 |
| Shared mutation probabilities | 1.058 | 1.034 | 1.211 | 5/8 |
| Lock existing learning settings | 1.092 | 1.406 | 1.755 | 5/8 |
| Shared learning settings | 1.055 | 1.188 | 1.556 | 5/8 |
| Both groups shared | 1.075 | 1.140 | 1.063 | 3/8 |
| No developmental pruning | 1.094 | 1.184 | 1.334 | 4/8 |

Holding existing mutation probabilities increased mean family size by 33.0%, with four worlds above control. Moving everyone to shared defaults gave +13.6% with five above control. The effect of shared rates changed direction relative to the previous two competitions. Holding existing learning settings gave +64.7%, but only five worlds were higher. **Sharing both sets of parameters at once changed the mean by −0.3%** and only three worlds were higher. These interventions interact, and a few growing families can dominate a mean.

I would simplify the mutation schedule after the two repairs, keeping the recurrence toggle separate. There is no consistent evidence here that continued evolution of all 17 probabilities pays for its complexity. For existing populations, freezing settings at their inherited values is a useful first comparison before discarding accumulated differences.

### Fewer broad mutations in the production simulator

I ran the four ordinary configuration combinations through the release ecology CLI. The 32 runs used eight matched initial seeds. The weight column is the starting probability of the current broad edit. With inherited mutation rates enabled, the 10% starting probability can drift. Each entry is an equal-weight average of eight worlds. The final 1,000 turns supply the rates, with births, plant meals, kills and carrion meals per 1,000 organism-turns. Survival is through age 100. Living descendants are counted at turn 10,000.

| Mutation probabilities | Weight | Living | Survival | Births | Plants | Kills | Carrion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Evolving | 50% | 2,391.0 | 53.0% | 6.33 | 13.61 | 4.60 | 0.77 |
| Fixed | 50% | 2,477.9 | 51.2% | 6.53 | 13.26 | 4.46 | 0.82 |
| Evolving | 10% | 3,015.5 | 48.3% | 7.38 | 11.44 | 4.69 | 1.03 |
| Fixed | 10% | 3,178.4 | 44.8% | 8.12 | 11.17 | 4.50 | 1.07 |

At 50%, fixing the probabilities changed mean population by +3.6%, with five seeds higher, and survival by −1.8 percentage points, with three higher. This is weak evidence for a performance benefit in either direction. The reason to consider removing the probability genes is simplicity.

At 10% with evolving probabilities, six of eight populations were larger, but just one had higher survival. More organisms can share a finite food supply. In that arm, mean total plant meals per world rose from 30,124 to 32,927 even as the rate per organism-turn fell. Neither count by itself establishes better controllers.

### Starting from randomly generated brains

I started over on eight unused seeds and compared three runs from each identical turn-zero file. **Current** used the production simulator. **One weight** kept the ordinary edit probability and retained at most one changed weight each time the operation fired. **Simplified** combined local weight edits, local motor-bias edits, the split guard, fixed mutation probabilities and the six fixed learning settings. The simplified version retained normal weight updates, pruning and the feedback switch. All three used the usual life cycle. No parameter was chosen by ranking individual organisms.

| Rule | Living | Survival | Births | Plants | Kills | Carrion |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Current | 2,660.9 | 50.3% | 6.74 | 13.02 | 4.83 | 0.86 |
| One weight | 2,861.6 | 43.5% | 8.09 | 12.18 | 5.62 | 0.92 |
| Simplified | 2,268.8 | 49.3% | 6.89 | 14.40 | 5.53 | 0.62 |

One local weight edit gave 7.5% more living descendants on average and 6.9 percentage points lower survival to age 100. Six worlds had larger populations. Six had lower survival. The combined simplification produced 14.7% fewer living descendants than current, with two of eight worlds higher. The difference in turnover matters when interpreting population size.

| Mean at turn 10,000 | Current | One weight | Simplified |
| --- | ---: | ---: | ---: |
| Hidden neurons per organism | 3.44 | 4.98 | 2.62 |
| Hidden neurons with no route to an action | 32.0% | 35.5% | 14.0% |
| Inherited links per organism | 13.19 | 14.82 | 13.51 |
| Visual inputs with an action route, out of 36 | 6.58 | 6.46 | 7.00 |
| Mean body mass | 293 | 237 | 366 |
| Surviving founder labels per world | 2.63 | 2.50 | 1.50 |

The combined version reduced the disconnected share in seven worlds. The intervention changed several things together, so it cannot isolate the contribution of the split guard. The local weight edit alone grew larger networks without improving visual coverage. These figures are equal-weight world means on new seeds. The earlier 28.5% figure pooled individual neurons across the established worlds.

I then put a random sample of an alternative population and a random sample of the matching current population in the same fresh world. I started with equal numbers, disabled ordinary and meta-mutation and swapped starting positions in a second run. This compares **whole inherited organisms**, including size, color and vision, under ordinary energy and learning rules. It removes further genetic change during evaluation. It does not separate neural quality from the rest of the body.

The final columns give the alternative's share of living descendants after 1,500 turns, averaged across both placements. Above 50% means the alternative had more survivors than its matched current population. Each comparison was head to head against the current population, never a three-way contest.

| Seed | Current living | One weight living | Simplified living | One weight share | Simplified share |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 359 | 2,633 | 3,091 | 2,138 | 92.2% | 42.9% |
| 401 | 2,479 | 2,938 | 1,638 | 97.4% | 62.9% |
| 457 | 1,919 | 2,836 | 3,463 | 57.2% | 85.5% |
| 499 | 2,506 | 1,911 | 1,924 | 19.9% | 35.4% |
| 547 | 3,346 | 2,899 | 1,480 | 10.3% | 25.6% |
| 593 | 2,560 | 2,760 | 3,041 | 91.3% | 95.6% |
| 643 | 3,302 | 3,516 | 2,570 | 93.7% | 16.5% |
| 683 | 2,542 | 2,942 | 1,896 | 87.9% | 69.4% |

**The one-weight change earned a trial as the default.** It took an average of **68.7%** of living descendants and led in **six of eight** fresh head-to-head comparisons. At 400 turns the corresponding share was 56.7%, with five worlds higher. Omitting each source seed in turn gave final means between 64.6% and 77.1%. It lost badly on seeds 499 and 547. Its advantage came alongside differences in body mass, competition and turnover.

**I would leave the other changes separate.** The bundled simplification took 59.3% at 400 turns and 54.2% at 1,500 turns, leading in four of eight at the end. Omitting one world at a time gave means of 48.3% to 59.6%. The simpler version can evolve viable controllers. These runs give little reason to expect the entire bundle to outperform the current system consistently.

## Experiment integrity and code simplification

### A control that changes the food supply

The [birth path](../../../world-sim/src/spawn/organisms.rs#L28-L35) consumes the same mutable random stream as [plant regrowth jitter and plant color](../../../world-sim/src/spawn/food.rs#L62-L92). The [global mutation multiplier](../../../brain/src/genome/mod.rs#L235-L240) does not turn off mutation of the probabilities themselves. This is deterministic within a run. Changing the number of draws in an operator can still change the environment in a paired experiment.

I made three pairs of small worlds with width 20 and 250 independent founders. Ordinary mutation had a zero multiplier in both arms. Only the option to evolve mutation probabilities differed. All pairs began with the same food and physical state. In every pair plant schedules differed by turn 5. At turn 150 the living organisms still agreed exactly in identity, position, orientation, energy and health, and current food matched. Every surviving descendant still matched its own founder's genome after excluding mutation probabilities. After 300 turns the pairs differed in population.

| Seed | Meta-mutation on | Meta-mutation off |
| ---: | ---: | ---: |
| 31 | 252 | 243 |
| 67 | 288 | 270 |
| 109 | 251 | 252 |

**Give mutation a dedicated random stream** and make a zero global rate an exact genome copy. A deterministic key using the world seed, parent ID and birth ordinal can isolate one birth from other births. A separate environment stream is sufficient to prevent unused mutation draws from changing food. Legitimate differences in what gets eaten should still change the ecosystem. For a mutation-free control on the current build, use both `--set global_mutation_rate_modifier=0` and `--set meta_mutation_enabled=false`.

### Use the genome as the source of its own dimensions

- Keep counts in founder configuration for initialization. In an organism, derive hidden count and inherited link count from vector lengths. The [current representation](../../../types/src/lib.rs#L317-L408) stores both counts, two parallel hidden vectors and a variable-length list of eight action biases. [Intake](../../../brain/src/genome/sanitization.rs#L4-L54) and [mutation](../../../brain/src/genome/sanitization.rs#L123-L141) have to keep all of them synchronized.
- Store each hidden unit's bias and time constant together. Use a fixed array for the eight action biases. Retain sorted unique edges, valid endpoint checks and the separate runtime connection count. Masking and pruning make the expressed count different.
- [Link creation](../../../brain/src/genome/synapse_creation.rs#L4-L130) gives every missing ordered pair a random priority and takes the smallest. An initial brain with 43 sensory inputs, eight actions and ten links has 334 unoccupied pairs. Picking an available pair by random trial takes about 1.03 draws on average at that density. Bound the number of retries and fall back to picking the nth eligible pair in stable order for dense graphs. This is a simplification of the sampler. No end-to-end speedup was measured.

## Ancestry and diversity answer different questions

Each world started with 2,000 independently sampled genomes. At turn 10,000 the surviving founder counts were **4, 1, 2, 2, 2, 2, 1, 2** in seed order. The simulator's `species_id` follows the founding ancestor. It does not identify a species or a distinct behavior.

Averaged across worlds, the number of distinct whole genomes divided by population was **99.96%**. Excluding the 17 probabilities gave **94.27%**. Comparing only the inherited controller topology and parameters gave **86.46%**. That final comparison includes dormant DNA, vision distance and the recurrence switch, and excludes plasticity settings and lifecycle genes. Exact differences in floating-point values need not result in different behavior. Report founding ancestry and controller variation separately. These figures do not justify adding protection for rare lineages or injecting new organisms.

## Methods and reproducibility

All runs used revision `488012e836331650c5ab24182b10cd1c7f128852`. Except for the explicitly reduced randomness control, all worlds used the checked-in 40-unit periodic cube, 2,000 founders, 170° vision, 90° interaction, the usual plants and no injections. Scorecard collection used two intent workers and a 200-turn report interval. The current [CLI guide](../../../docs/cli.md) documents its units and the world/metrics pairing.

- **Established worlds.** Seeds 31, 67, 109, 149, 197, 233, 271 and 313. Read full paired checkpoints at 0, 1,000, 4,000 and 10,000. Traverse forward from sensor nodes and backward from the eight actions over expressed connections. Include delayed links when enabled. Connectivity establishes a possible route, independent of activation, sign and saturation.
- **Unmodified census.** Log regular births from 10,001 through 10,600. Compare values immediately before and after each operation, before later structural edits. A rate-only birth is one with at least one changed rate and no other inherited change.
- **Randomized comparisons.** A separate deterministic hash of seed, child ID and an assignment salt selected a treatment. Every world contained the ordinary control and each competing arm. Adults already alive at the checkpoint kept their own policies. Record birth and death events with parent and child IDs. Entrants were counted regardless of survival. The mutation panel covered 341,243 births over 2,400 entry turns, the lifetime panel 274,741 births over 2,000 entry turns. Both had 400 additional turns of follow-up. Control counts were 79,092 and 45,953 respectively. Newborns inherited any genetic changes in their parent. The one-birth intervention itself was reassigned, and lifetime brain interventions did not alter passed-on DNA.
- **Mutation implementation.** Generate ordinary candidate edits before undoing the unwanted changes. In the local arm, uniformly retain a single numerically changed weight if any, using a separate hash. This keeps the immediate random draws comparable and allows later operations on the resulting genome. Directly sampling a link and perturbing it could produce a slightly different distribution at the bounds.
- **Family competition.** Every child of an original adult gets an independently assigned rule. All further descendants of that child keep the rule. Analyze only the new families started in the first 400 turns. Count living members, including an original child if still alive, per assigned child at elapsed turns 400, 1,200 and 2,400. Pool assignment repeats within each source seed and then take equal-weight seed means. Three assignments used salts 113, 293 and 397. The narrower follow-up used 641 and 811. The final local-weight comparison used 1,039 and 1,297.
- **Fresh worlds.** Seeds 359, 401, 457, 499, 547, 593, 643 and 683. Each alternative started from the same turn-zero file as the ordinary version. For the final head-to-head comparisons, draw 1,000 whole inherited genomes with replacement from each surviving population. Use the same standard sample against both alternatives. In a new world seeded with 21,000 plus the source seed, interleave the two groups and swap each pair in a second replay. Verify identical positions, headings, food and initial random state across swaps. Starting energy follows the default body-mass rule. Both mutation settings were off. Check that each survivor has its assigned founder's entire genome. Average each pair's share of living nonfounders before averaging across the eight source seeds. The 400-turn read is a sensitivity check.
- **Checks and scope.** The production release CLI ran the ordinary ecology sweep and advanced the competitions after founder placement. The temporary build with interventions disabled reproduced the production world and metrics bytes in short replays. Repeated intervention launches reproduced identical output. The normal and intervention worlds still diverge as behavior changes. The birth and death logs reconciled with all 72 final populations in the newborn and family experiments. The independent units are the source seeds. These are many exploratory comparisons of interacting organisms in one environment, with only eight independent source worlds per panel. Small differences remain inconclusive. Direct-offspring comparisons use ratios of the two seed-weighted means. The number of seeds with a positive difference describes consistency, without a statistical significance threshold. A consistent immediate gain provides no guarantee of longer-term innovation.

The local run directory is `artifacts/research/runs/diagnostics/genome-evolution-audit/`. It contains the methods, build recipes, 70 checkpoint pairs stored in `checkpoints.zip`, scorecards, compressed birth and death logs, summaries by seed and the rendered report. The release comparison can be reproduced from the repository root with the command below, using a fresh output directory.

```sh
cargo run -p cli --release -- ecology \
  --grid meta_mutation_enabled=true,false seed.mutation_rate_synapse_weight_perturbation=0.5,0.1 \
  --seeds 31,67,109,149,197,233,271,313 --to 10000 \
  --baseline meta_mutation_enabled=true,seed.mutation_rate_synapse_weight_perturbation=0.5 \
  --report-every 200 --threads 2 --jobs 4 \
  --out-dir artifacts/research/runs/diagnostics/genome-evolution-audit/recheck
```
