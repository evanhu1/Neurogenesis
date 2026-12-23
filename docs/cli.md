# ADR 002 · Make each world an explicit file

**Status** Accepted, revised 2026-12-22

## Context

A researcher needs to branch a population at a known turn, replay a run and
compare the same measurements across the terminal and browser. The main user
of the CLI is a language model tuning the universe. It reads text, pays for
every word of it, and forgets what it did last week.

## Decision

A world is one file that holds the simulation and its recorded history. Each
command reads a file, does one thing and exits. Output is short text, or JSON
with `--json`. Every score is logged with the program that earned it.

## Consequences

`cp` forks a world. Nothing runs between commands. A world needs one writer at
a time, so give concurrent runs different files. The CLI and the server share
the same reports.

## Run it

`cargo cli` builds the release binary if the source changed, then runs it. A
rebuild takes about 12 seconds. The binary refuses to run or score a universe
older than the source, so a stale build cannot mislead you.

```sh
cargo cli new w.bin --seed 3 --to 1500
cargo cli show w.bin
cargo cli kinds w.bin
cargo cli score --note "what I changed"
cargo cli help score
```

Put worlds you want to keep under `artifacts/research/runs/`. A misspelled
command, field, column or setting reports the valid or closest names.

## Make and run worlds

| Command | Effect |
| --- | --- |
| `new WORLD [--seed N] [--to T]` | Create a world and run it to turn T |
| `run WORLD T` | Run to turn T, or `+N` for N more turns |
| `settings [TEXT]` | List settings and defaults, filtered by name |

- `--set KEY=VALUE` overrides a setting. A bare name works; `organism.KEY` also
  names the group. The groups are `environment`, `genome`, `mutation`,
  `organism` and `brain`.
- `run --set` changes the laws of a living world from that turn on. `show`
  lists such changes. The width of the world cannot change.
- `run --out FILE` leaves the original alone, so one evolved world can face
  several futures.
- `new --founder WORLD:ID` founds a world with the genome of a living organism.
  Repeat it for a mixed population. Each founder draws from the list.
- Both commands print a row of history as they go and save at each row.
  Repeat an interrupted `run` to finish it. `--rows` and `--cols` shape the
  table. The last line gives the speed.
- A seed and settings always give the same world, at any `--threads`. To study
  a run that `score` logged, make it again with `new --seed N --to T`.

### Settings for controls

- `global_mutation_rate_modifier=0` makes every child an exact genetic copy.
  Otherwise it scales every mutation chance, each capped at 0.5.
- `runtime_plasticity_enabled=false` stops learning during life.
- `force_random_actions=true` drives the motors at random and skips the brain.
- `mutation_rate_recurrent_inputs=0` keeps each line's recurrence switch fixed.
- `consume_on_kill=false` leaves a kill as remains for anyone to eat.
- `world_width=20 num_organisms=250`, set together, make a small world with the
  usual founder density.

## Read worlds

| Command | Shows |
| --- | --- |
| `show WORLD` | Settings changed, population, food, history, deaths, diet, founder lines |
| `history WORLD [--rows N] [--from T] [--cols LIST]` | Counts and rates over time |
| `kinds WORLD` | Each new kind: parent kind, success, diet, population over time, traits |
| `genes WORLD [FILTER]` | Each inherited trait's distribution and change since the start |
| `find WORLD [FILTER] [--fields LIST] [--sort FIELD] [--limit N]` | Living organisms |
| `hist WORLD FIELD [FILTER]` | A histogram |
| `life WORLD ID` | One organism, alive or dead: its life, ancestors, senses and last decision |
| `brain WORLD ID [--view synapses\|activations\|dot]` | Its neural network |

- A **filter** joins comparisons with `and` or `or`, read left to right:
  `'kind == 7782 and prey > 3'`. Quote it. `reproduction_ready` is 0 or 1.
- **Kinds** are the ones [the score](adr/010-universe-tuning.md) counts, before
  the twin's lucky ones are subtracted. A kind is named by the ID of its first
  member. `stock` is everyone else. `births` and `expected` cover the line that
  proved the kind; `members` counts everyone ever born into it.
- `species` is the ID of the founder an organism descends from.
- **History** averages turns within each row. Counts such as `births` are per
  turn. Columns ending in `_rate` pool 100 turns, or `new --report-every`, and
  land in the row where that interval ends.
- `prey` counts meals of dead animals. `show` separates fresh kills from
  carrion. `survival` is the share of young alive at age 100.
- Worlds made in the browser keep no record of past lives, so `kinds` and the
  ancestors in `life` need a world made by `new`.

## Score programs

`score` runs each seed twice, once normally and once with inheritance shuffled,
and reports richness as [ADR 010](adr/010-universe-tuning.md) defines it.

```sh
cargo cli score --seeds 1-8 --to 1500
cargo cli score --grid food_energy=80,100 --grid motor_energy_cost=0.4,0.2
cargo cli score --vs main --note "cheaper brains"
cargo cli log
```

- Every finished run goes to `artifacts/research/scores.jsonl`. Asking again
  reads the log and runs only what is missing. More seeds cost only the new
  ones, and an interrupted score resumes.
- `--grid KEY=V1,V2` compares values. Repeat it for every combination. The first
  row is the baseline.
- `--vs PROGRAM` compares with a Git revision or a program ID from `log`. It
  builds that universe with the current kernel and CLI if it needs new runs.
- `change` is the mean difference from the baseline on the same seeds, `se` its
  standard error, and `up` and `down` the number of seeds that rose and fell.
  Trust a change of at least two or three standard errors, on fresh seeds.
- `new` minus `lucky` is richness. `alive` is the final population. The other
  columns are means from the last tenth of the run.
- Each scored program's source is kept in `artifacts/research/programs/ID`.
  Compare two with `diff -r`, or copy one back over `universe/`.
- `log` marks a score with `*` when the kernel or metrics changed since. Those
  scores are never reused.
