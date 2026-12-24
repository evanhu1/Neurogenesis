# ADR 010 · Tune the universe as a program

**Status** Accepted on 2026-12-22, revised on 2026-12-23

## Context

The tuner in the fine-tuning argument chooses the laws of a universe. Here
the tuner is a language model and the laws are source code. The aim is the
richest life from the fewest and most general rules. The tuner needs one
program to edit, a measure of richness and a measure of size.

The first program grew to 146,677 bytes by adding a rule for each behavior we
hoped to see: sunburn, stamina, swarms, courtship, learning. Most of those
rules did nothing or did harm. The program that replaced it has 18,246 bytes
and breeds ten times as many new kinds.

## Decision

Split the simulation into two crates.

- [`kernel`](../../kernel/) holds what every universe shares: periodic 3D
  space, bodies that cannot overlap, time, births, deaths, saving, threads and
  the count of new kinds.
- [`universe`](../../universe/) is the program. It holds everything else.

The kernel knows no biology. It moves organisms and items, and it treats
their genomes, living state and item kinds as opaque data. A program
implements `kernel::Universe`: `start` places the first life and `step` runs
one turn. The kernel then hands observers what changed: births, food and the
dead themselves. The program keeps no counters. Edit it in place and let Git
hold the variants.

### The laws

The universe is open water that wraps in all three directions. It has no
floor, surface or sun.

1. **Matter is conserved.** It is dissolved, adrift as food, or alive.
2. **Food rises in places.** Each turn a share of what is dissolved rises
   around fixed blooms, each with its own scent. A share of the food nobody
   has eaten dissolves again.
3. **An animal is matter with a genome.** Its size is its energy.
4. **Scent is an angle on a wheel**, and so is taste. A mouth takes more of
   what it bites the closer the scent is to its own angle.
5. **An animal bites whatever is nearest ahead of it**, food or animal, and
   keeps what it bites off. Its reach grows as a length and its bite as an
   area.
6. **Swimming costs energy**, the same share of the body for each length
   swum. Nothing else does. An animal below the least energy dies, and its
   body becomes food.
7. **A ripe animal divides** into two equal halves.
8. **Scents spread in the water.** An animal smells which way each of the
   three primary odors grows stronger. It feels which way its nearest neighbor
   is, how well that neighbor suits its mouth, and how well it suits the
   neighbor's.
9. **A brain is a list of links** from a sense to an action, each with a
   weight. The actions are how strongly to follow each odor and the neighbor,
   how fast to swim, how large to grow before dividing, and what scent and
   taste to have now. Four more write into cells that the brain senses a turn
   later: its memory. At each birth a weight may shift, a link may vanish and
   a random link may appear.

The first animals have no links at all. They drift, bite what they meet and
divide. Every instinct is evolved.

| File in `universe/src` | Holds |
| --- | --- |
| `settings.rs` | The width, the founders, the blooms and the matter, settable with `--set` |
| `parts.rs` | The names that tools share: senses, actions, motors, meals, food |
| `genome.rs` | The links, how they think and how a birth changes them |
| `organism.rs` | Scent, taste, costs, sensing and acting |
| `water.rs` | The spreading odors |
| `environment.rs` | Blooms, rising food and fading |
| `turn.rs` | The order of a turn: think, feed, live, breed, swim, renew |

A new sense or action is one more name in `parts.rs` and the line that
computes it. Evolution finds the links.

### Richness

`cargo cli score` runs one world for each seed and reports two numbers.

**New kinds** counts the inventions that inheritance made successful. A line
of descent is a new kind when all of these hold.

1. It starts with a mutant.
2. Its members had more offspring per life than relatives of their own family
   that were born in the same 100 turns and the same part of the sea.
3. The gain is larger than luck explains, given how unevenly that family
   breeds and how many lines were tried.

The count takes the clearest line in the family tree, splits it off and looks
again on both sides. So a kind counts once, however long it lasts. A line
that wins only by living in a good place or a good time does not count.

**Variety** counts the ways of life that exist side by side: how many equal
and entirely distinct ways to smell and eat would be as varied as the living
animals are. It is the inverse of the mean likeness of two animals.

The kernel observes births, places and mutations itself, so a program cannot
fake a new kind.

The first version of the count compared each line with the average of the
whole world and subtracted the same count from a twin world with shuffled
inheritance. It counted one fast breeder again and again: a small program
scored 587, and 704 when every child was an exact copy of its parent, where
nothing new can arise. The new count finds nothing in such worlds and nothing
in shuffled ones, so the twin is gone and a score costs half as much. In
made-up family trees with known inventions it found 33 of 48 and no false
ones.

It has two limits. It misses small gains: in a toy sea of 800 animals, a line
that bred 30% better went unseen. And it sees mostly the opening burst, when
an empty sea fills with kinds. Evolution goes on after that, more slowly. At
turn 48,000, animals given genomes from turn 12,000 or 24,000 lost to those of
the day. Genomes from turn 36,000 held their own.

### Program size

A program's bytes are the size of `universe/src` without its tests. Report it
beside richness. Do not blend them into one number. Keep a program when no
other has both more richness and fewer bytes.

### The loop

1. Read the log below. Choose one change to `universe/src`. Try to delete
   before adding.
2. Run `cargo test -p universe`, then `cargo cli score --vs main --note "..."`.
3. Look at a world with `show`, `kinds` and `species` to learn why the score moved.
4. Repeat a gain on fresh seeds, such as `--seeds 9-24`, before believing it.
5. Commit a program worth keeping and add its row to the log. Log failures too.
   `cargo cli log` has every run, including those never committed.

Do not edit `kernel/`, `cli/` or the seeds to raise the score. If the measure
is wrong, fix it, say so here and score the old programs again.

## Consequences

Eight worlds of 6,000 turns take about three minutes, one core each. The score
is noisy, so compare means over several seeds.

Two instincts arise in every world we have read. Nearly all animals approach a
neighbor that suits their mouth. And nearly all change their scent when they
suit a neighbor's mouth, so that it no longer finds them good to eat. In some
worlds a memory cell keeps up this disguise after the hunter has gone. Nobody
wrote either one.

All species live alike in one respect: they eat each other more than they
graze. The old program had species of pure grazers, and its animals leaned
harder on their senses, because it gave them ready-made signals and instincts.

`score --vs` cannot build a program older than this revision, because the
kernel's interface changed. Worlds saved by older programs do not load.

### What went, and why

Each rule was tested by taking it out, most of them in eight worlds. *Wits*
measures how much animals live by their senses. Half of an evolved world gets
the senses of random others and mutation stops. Wits of 100 means that the
odds of that half fall by a factor of *e* each generation.

| Gone | Without it |
| --- | --- |
| Sunburn | 60% more births and 13% more animals. It killed and taught nothing |
| Sunlight, depth, latitude | 90% more births, twice the animals |
| Health, stamina and a gut | Energy alone does the work of all three |
| Courtship and mixed genes | Clones won 10 of 12 contests against mixers |
| Learning within a life | It never beat none |
| Hidden neurons, weight limits, splitting links | Nothing lost |
| Founders born with instincts | Blank founders evolve their own |
| Leaps, alarms, swarms, light, touch | Left out from the start, and not missed |
| Sensing wakes, pain, one's own energy, the taste and size of what is ahead | Animals given a stranger's did as well |
| Three free odors for a skin | An angle on a wheel gave 14 ways to live in place of 8 |
| Agility that falls with size | Wits rose from 92 to 140 |
| A cost of living | New kinds rose from 12 to 20 |
| An opening angle for the mouth | New kinds rose from 18 to 25 |
| The strength of an odor | New kinds rose from 28 to 32 |
| The distance of a neighbor | Wits rose from 155 to 178 |
| Blooms that move | No change |

These rules proved necessary, or paid for themselves.

| Kept | Without it |
| --- | --- |
| Food in places, fading, two rates, remains | Fewer kinds or fewer animals |
| Sensing what suits the mouth | A quarter as many new kinds |
| Sensing whom one suits | Wits fell from 155 to 131 |
| A choice of speed | New kinds fell from 32 to 21, and chases ended |
| A choice of size | All animals grew alike in size |
| A cost of swimming | One animal in a hundred still grazed |
| Reach and bite that grow with size | More kinds, but wits fell from 155 to 110 |
| Four cells of memory | New kinds fell from 43 to 35. Animals given a stranger's memory leave about half as many descendants each generation |

Two faults came to light on the way: food could rise with no energy in it,
and neighboring seeds shared their founders' mutations. Both are fixed.

### Log

| Program | Seeds | Turns | New kinds | Variety | Bytes | Note |
| --- | --- | --- | --- | --- | --- | --- |
| Starting universe | 1–8 | 6,000 | 3.6 ± 0.5 | | 114,698 | Counted again |
| Early ocean | 1–8 | 6,000 | 3.5 ± 0.6 | | 140,739 | Counted again |
| Layered blooms | 1–8 | 6,000 | 4.6 ± 1.0 | 3 | 146,677 | Counted again |
| Smaller ocean | 1–16 | 6,000 | 45.6 ± 1.3 | 31 | 18,246 | The nine laws above. 3,048 alive |
| Smaller ocean, twice as long | 1–8 | 12,000 | 47.1 ± 2.3 | 36 | 18,246 | |
| Smaller ocean, four times as long | 1–8 | 24,000 | 48.0 ± 2.1 | 36 | 18,246 | Every world bred 41 or more |

### Log under the first count

These scores overstate, as told above, and cannot be compared with those of
today. The notes still tell what was tried.

| Program | Seeds | Turns | Richness | Bytes | Note |
| --- | --- | --- | --- | --- | --- |
| Starting universe | 1–4 | 1,500 | 3.0 | 109,501 | Per seed 4, 4, 1, 3 |
| Six standard parts | 1–4 | 1,500 | 3.0 | 114,614 | Same behavior, reorganized |
| Changeable settings | 1–8 | 1,500 | 2.5 | 114,698 | Same behavior; `run --set` needs one more method |
| Early ocean | 1–8 | 1,500 | 0.0 | 137,928 | Smell, wake and light replace eyes, and neighbors of like scent mix genes. Escape reactions evolve by turn 24,000, but a generation takes 240 turns, too long for a new kind to prove itself in 1,500 |
| Blooms and courtship | 1–8 | 1,500 | 0.0 | 142,101 | Plankton drifts in short-lived blooms, midday sun burns, sprinting tires, and two willing parents make a child. Hunters and grazers now split into species, but by turn 100,000 their minds shrink to two to four reflexes. Learning within a life is now off by default: it never beat none, and learning gated by reward did worse |
| Leaps and latitudes | 1–8 | 1,500 | 0.0 | 143,744 | Small bodies can leap from danger. The sun burns only above a safe depth and is strongest at the equator, where most blooms grow. A well-fed loner can bud. Alarm scents from dead or startled kin were tried and dropped: false alarms dulled the response to real hunters |
| Strains and swarms | 1–8 | 1,500 | 0.0 | 146,661 | Plankton comes in three scents and vent bacteria in a fourth. A grazer digests best what smells like itself, and it mates with its like, so grazers split into a species for each scent, with hunters above them. This needs uneaten plankton to fade: without that, the food nobody wants locks up the supply and the ocean empties. A crowd of lookalikes confuses a hunter, and swarms grow denser. Tried and dropped: thickets to hide in (animals ignored them), plankton that evolves away from its grazers (one world fell to a single species), extra vents and sinking remains (more animals, no more kinds) |
| Layered blooms | 1–24 | 1,500 | 1.5 | 146,677 | Each plankton strain blooms at its own depth: 6, 14 or 22 units down. The deeper two lie out of the midday sun, so they feed grazers all day. At 20,000 turns the ocean holds 8,450 animals instead of 4,582, and hunters kill three times as many. Seeds 9–24 alone scored 1.6. Tried and dropped: hunters that break up a swarm together (fewer kills), newborns that grow up (fewer animals, minds worth no more), bigger bites for hunters (no gain), and strains that must each be caught in their own way (species lived more differently, but hunters dwindled). Then tried on top of the layers and dropped: founders with 20 or 40 connections (minds worth no more), cheaper swimming behind others or along the crowd's current (more animals, but neighbors' headings stayed as scattered as before, so no schools), bites that need a burst of speed and whiskers that feel a body before it is in reach (hunters evolved no pounce), and dearer swimming (a quarter of the animals, and still no ambush) |
| Starting universe, longer run | 1–16 | 6,000 | 2.9 | 114,698 | 2,467 alive and 159,000 births in each world. Four of 16 seeds scored below zero |
| Early ocean, longer run | 1–16 | 6,000 | 1.4 | 140,739 | 4,017 alive. The ocean as first merged, before blooms, courtship, leaps, strains and layers |
| Layered blooms, longer run | 1–16 | 6,000 | 13.5 | 146,677 | 6,330 alive. Every seed scored 5 or more, and seeds 9–16 alone 17.5. Births are fewer than in the starting universe, about 104,000, so this is not a boom |
| Layered blooms, learning on | 1–16 | 6,000 | 7.6 | 146,677 | `--set brain.runtime_plasticity_enabled=true`: 5.9 ± 3.1 below the row above on the same seeds, down on 11 of 16, with 3,774 alive. Learning stays off |
| Starting universe, twice as long | 1–8 | 12,000 | -1.0 | 114,698 | 9.4 new kinds a run, but 10.4 in the shuffled twin: they were luck |
| Early ocean, twice as long | 1–8 | 12,000 | 1.9 | 140,739 | 14.1 new kinds, 12.3 by luck |
| Layered blooms, twice as long | 1–8 | 12,000 | 27.6 | 146,677 | 28.9 new kinds, 1.3 by luck. These seeds scored 9.5 at 6,000, so new kinds keep coming |
