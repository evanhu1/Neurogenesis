# ADR 010 · Tune the universe as a program

**Status** Accepted on 2026-12-22, revised on 2026-12-24

## Context

The tuner in the fine-tuning argument chooses the laws of a universe. Here
the tuner is a language model and the laws are source code. The aim is the
richest life from the fewest and most general rules. The tuner needs one
program to edit, a measure of richness and a measure of size.

The first program grew to 146,677 bytes by adding a rule for each behavior we
hoped to see: sunburn, stamina, swarms, courtship, learning. Most of those
rules did nothing or did harm. Today's program has 8,531 bytes and breeds
44 times as many new kinds.

## Decision

Split the simulation into two crates.

- [`kernel`](../../kernel/) holds what every universe shares: periodic 3D
  space, bodies that cannot overlap, time, births, deaths, saving, threads and
  the count of new kinds.
- [`universe`](../../universe/) is the program. It holds everything else.

The kernel knows no biology. It moves bodies and treats their genomes and
living state as opaque data. A program implements `kernel::Universe`: `start`
places the first life and `step` runs one turn. The kernel then hands
observers what changed: moves, births and the dead themselves. Edit the
program in place and let Git hold the variants.

### The laws

The universe is open water that wraps in all three directions. It has no
floor, surface, sun, weather or places. It is measured in animals: one divides
at size 1, and one unit is as far as it can bite, or swim in a turn. It has
nine laws.

1. **Matter is conserved.** It is dissolved or alive, and what is dissolved
   is spread evenly.
2. **An animal is matter with a genome.** Its size is its energy. Its surface
   grows more slowly, as the size to the power of two thirds.
3. **It has three scents for life:** the one its skin gives off, the one its
   mouth suits and the one its nose knows. A scent is three numbers from 0
   to 1.
4. **It drinks through its surface**, more where the water holds more.
5. **It feels two neighbors:** the one whose skin best suits its mouth and the
   one whose skin best suits its nose. Both count for more the closer they
   are.
6. **It bites the first of them** once within one unit. It takes a share of
   its own surface, more the better that skin suits its mouth.
7. **Swimming costs energy**, more the faster, and the same for every size.
8. **Its brain is a table of weights** from every sense to every action. It
   senses how strongly each of the two is felt, and four cells. It sets how
   strongly to bend its heading to or from each of the two, how fast to swim
   and the four cells, which it senses a turn later: its memory.
9. **It divides into equal halves** at size 1. One number of the child's
   genome shifts. An animal smaller than half a newborn dissolves.

The first animal is alone. Its three scents are the same and its table is
blank. It drifts, drinks and divides, and its children eat each other until
one is born whose skin does not suit their mouths. Every instinct is evolved.

| File in `universe/src` | Holds |
| --- | --- |
| `settings.rs` | The width of the sea and its matter, settable with `--set` |
| `parts.rs` | The names that tools share: senses, actions, meals and a life |
| `genome.rs` | The three scents and the table, how it thinks and how a birth changes it |
| `organism.rs` | How well a skin suits a mouth or nose, and what an animal feels |
| `turn.rs` | The order of a turn: all think, then each feeds, swims and divides |

A new sense or action is one more name in `parts.rs` and the line that
computes it. Evolution finds the weights.

### Richness

`cargo cli score` runs one world for each seed and reports three numbers.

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

**Late** counts only the kinds founded in the second half of the run. It is
zero once evolution has stalled.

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
ones. In a world whose mutations are too small to change an animal it finds no
kind at all. When mutation all but stopped at half time, it still reported 2.5
late kinds a world: earlier gains, dated too late. So a late count below three
means nothing.

It has two limits. It misses small gains: in a toy sea of 800 animals, a line
that bred 30% better went unseen. And it grows with numbers and crowding: half
as much matter again in the same sea gave two thirds more new kinds and took
twice as long. So compare programs that take about as long to run. Nor does it
ask why a line breeds. When animals could swim two of their lengths in a turn,
the count rose by a third, but they raced past all they smelled and lived by no
sense at all. And without memory the count rises by a quarter, while every
animal moves alike. So look at how the animals live, too.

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

One rule at a time is slow, and rules depend on each other. It is faster to
make every doubtful rule a switch and every number a range, run a hundred and
sixty worlds with random draws, and fit all effects at once. Each world then
speaks about every rule.

Do not edit `kernel/`, `cli/` or the seeds to raise the score. If the measure
is wrong, fix it, say so here and score the old programs again.

## Consequences

Sixteen worlds of 6,000 turns take about 80 seconds, one core each. The score
is noisy, so compare means over several seeds.

No two worlds evolve the same habits. We read eight of them after 12,000
turns. In each, some animals chase prey and some shun it, some follow a scent
that their nose knows and some flee it. Two thirds of these habits hang on a
memory cell. The most common one differs. In three worlds it is to chase prey,
in one of them only while a cell is charged. In two it is to follow a scent
while a cell is charged. In the others it is to flee a scent, to speed up near
one, or to shun prey while a cell is charged. Nobody wrote any of them.

Evolution goes on. A world has bred 203 new kinds by turn 6,000, 387 by turn
24,000 and 555 by turn 48,000. In earlier programs hardly anything new arose
after turn 6,000. In time everyone wore a skin that no mouth suited. Nobody
died, so nobody could be born, for the living held nearly all matter. Now the
smallest dissolve and swimming costs energy, and matter keeps moving.

The price is in the senses. The first program gave its founders ready-made
signals and instincts, and its animals leaned harder on them: wits were 357
there and are about 65 here. And a nose that must learn whom to fear
makes for fewer escapes than a ready-made sense of danger.

`score --vs` cannot build a program older than this revision, because the
kernel's interface changed. Worlds and genomes saved by older programs do not
load.

### What went, and why

Two more measures guided the choice. *Wits* tells how much animals live by
their senses: half of an evolved world gets the senses of random others,
mutation stops, and the odds of that half fall by so many percent of a factor
of *e* each generation. *Ways* does the same with a stranger's way of
following the two neighbors and choosing its speed. It is high only when
animals of one world live by different habits.

| Gone | Without it |
| --- | --- |
| Sunburn | 60% more births and 13% more animals. It killed and taught nothing |
| Sunlight, depth, latitude | 90% more births, twice the animals |
| Health, stamina and a gut | Energy alone does the work of all three |
| Courtship and mixed genes | Clones won 10 of 12 contests against mixers |
| Learning within a life | It never beat none |
| Hidden neurons, weight limits, splitting links | Nothing lost |
| Founders born with instincts | A blank founder evolves its own |
| Leaps, alarms, swarms, light, touch | Left out from the start, and not missed |
| Agility that falls with size | Wits rose from 92 to 140 |
| A cost of living | New kinds rose by half |
| An opening angle for the mouth | New kinds rose by a third |
| Blooms, plankton and remains | As many new kinds, and variety 28 for 31. An animal drinks what is dissolved around it |
| A map of the water, spreading odors and the senses for them | Nothing lost. Animals only used the neighbor they felt |
| Feeling only the nearest neighbor | Two, each picked by a sense of its own, gave a fifth more new kinds, a quarter more variety and a third more ways to move |
| Biting whatever is nearest | Biting the most tempting gave a sixth more new kinds |
| A scent as an angle on a wheel | Three numbers gave half as many new kinds again and nearly twice the variety |
| A list of links that grows and shrinks | A full table with one mutation at a birth gave 80% more variety and more wits |
| A choice of size | New kinds and variety doubled, and ways rose by 40. Giants left room for few others |
| Drinking less the faster one swims | Wits rose by 82 and ways by 22, though variety fell by a third |
| Swimming that costs more for a longer body | Nothing lost. One price for all does as well |
| Water as prey without a scent | Variety tripled |
| A pool of founders, a limit on turning, headings with a roll | Nothing lost |
| A bite that reaches farther the longer the animal | On 16 fresh seeds new kinds rose from 214 to 275 in 12,000 turns, and animals chased their prey twice as much. But wits fell from 86 to 65, and the one in five that lived on water alone are gone |
| A constant among the senses | New kinds rose again, to 317, and nothing else moved clearly. A memory cell can hold a constant when an animal needs one |
| Units foreign to the animals | An animal divided at size 4 and swam two thirds of its length in a turn. With both set to 1, new kinds rose by a third and late ones more than doubled. But variety fell by a third, and wits from 96 to 79 |
| Skins and mouths that the brain changes from moment to moment | They faked variety: of 35 ways to smell and eat, 8 were left when all were calm. Scents for life give 20 |
| A sense of whom one tempts | A free nose, which can learn to know hunters, prey or kin, gave late kinds 12 for 5, variety 20 for 12 and ways to move 4.6 for 3.0. But wits fell from 193 to 74 |

| Kept | Without it |
| --- | --- |
| A surface that grows more slowly than size | New kinds fell from 315 to 245 and late ones from 88 to 48, though variety rose by a fifth |
| A cost of swimming | Nearly all swam at full speed all the time, and none lived mostly on water, where 38 in 100 do. Late kinds fell by a quarter |
| A choice of speed | Wits fell from 65 to 42, and ways from 44 to 30 |
| Four cells of memory | Ways fell from 44 to 4: all moved alike. Eight cells gave more kinds but halved variety |
| A heading that only bends | An animal that turned at once chased half as well. New kinds fell by a fifth, and ways from 39 to 15 |
| A nose | Wits fell from 65 to 51, and ways from 44 to 32 |
| A mouth that suits few skins | New kinds fell by five sixths. All smelled alike |
| Bites | New kinds fell from 190 to 14 |
| A least size | The starving never died. They filled the sea, and new kinds fell by four fifths |
| Closeness in what is felt | New kinds fell by four fifths, and wits from 83 to 10 |
| Limits to a scent | Skins fled from mouths without end. Nobody bit, nine in ten stood still, and wits fell from 83 to 3 |
| Swimming unless told otherwise | Blank animals at rest cost half the new kinds |
| Bodies that cannot overlap | Fewer new kinds and less variety |

Tried on the new program and dropped, because they earned nothing or cost
more than they gave: a third felt neighbor that smells like oneself, a second
nose, hunger and pain as senses, a child's share chosen by the parent, danger
that counts the hunter's size, speed that grows with length, bites as hard as
the animal swims, bites at everyone within reach, wants that set the speed,
mutations of a whole row or with rare great leaps, a copy of the parent's
memory for the child, a greatest age, a chance of dying, waste in bites,
drinking only the water one swims through, scents that fade as a plain inverse
square, which stalled evolution, following the sum of all one smells instead of
one neighbor, which made animals behave alike, and eating from afar, the more
the closer, which doubled the new kinds but halved variety and left the senses
idle.

The numbers that are left trade one good for another. Senses that reach
farther breed more new kinds, but fewer wits and habits. Slimmer bodies give
more variety and fewer wits. None gave both, so we kept round ones.

An earlier version of this record said that a wheel of scents beats three free
odors. That held only while no scent was a color like any other. It also said
that half of all descendants depend on memory. The loss was two fifths.

### Log

| Program | Seeds | Turns | New kinds | Variety | Bytes | Note |
| --- | --- | --- | --- | --- | --- | --- |
| Starting universe | 1–8 | 6,000 | 3.6 ± 0.5 | | 114,698 | Counted again |
| Early ocean | 1–8 | 6,000 | 3.5 ± 0.6 | | 140,739 | Counted again |
| Layered blooms | 1–8 | 6,000 | 4.6 ± 1.0 | 3 | 146,677 | Counted again |
| Smaller ocean | 1–16 | 6,000 | 45.6 ± 1.3 | 31 | 18,246 | Blooms, spreading odors, scents on a wheel, one nearest neighbor. 3,048 alive |
| Smaller ocean, twice as long | 1–8 | 12,000 | 47.1 ± 2.3 | 36 | 18,246 | |
| Smaller ocean, four times as long | 1–8 | 24,000 | 48.0 ± 2.1 | 36 | 18,246 | Every world bred 41 or more |
| Scents for life | 1–16 | 6,000 | 120.5 ± 2.5 | 30 | 8,658 | No blooms, no spreading odors, scents for life, a free nose, a full table of weights. 8,677 alive, 12.1 late |
| Scents for life, twice as long | 1–8 | 12,000 | 152.6 ± 6.2 | 32 | 8,658 | 16.0 late |
| Scents for life, four times as long | 1–8 | 24,000 | 188.8 ± 7.4 | 30 | 8,658 | 23.1 late, so new kinds keep coming |
| Animals as the unit | 1–16 | 6,000 | 153.8 ± 4.1 | 20 | 8,608 | The same laws with one number fewer. 8,758 alive, 29.4 late |
| Animals as the unit, fresh seeds | 31–38 | 6,000 | 152.6 ± 6.8 | 23 | 8,608 | 31.9 late. The program before it gave 120.8 ± 3.9 and 10.5 late on these seeds |
| Animals as the unit, twice as long | 1–8 | 12,000 | 210.4 ± 10.7 | 18 | 8,608 | 37.8 late |
| Animals as the unit, four times as long | 1–8 | 24,000 | 270.9 ± 6.9 | 23 | 8,608 | 52.0 late |
| Animals as the unit, eight times as long | 1–8 | 48,000 | 341.6 ± 9.0 | 24 | 8,608 | 67.1 late |
| One reach for all | 1–16 | 6,000 | 203.4 ± 5.3 | 22 | 8,531 | Every bite reaches one unit, and the brain senses no constant. 8,405 alive, 58.3 late |
| One reach for all, fresh seeds | 41–48 | 6,000 | 198.0 ± 10.3 | 23 | 8,531 | 54.1 late. The program before it gave 152.4 ± 8.6 and 33.8 late on these seeds |
| One reach for all, twice as long | 1–8 | 12,000 | 292.5 ± 11.3 | 26 | 8,531 | 80.6 late |
| One reach for all, four times as long | 1–8 | 24,000 | 386.9 ± 15.6 | 21 | 8,531 | 83.5 late |
| One reach for all, eight times as long | 1–8 | 48,000 | 554.5 ± 18.1 | 25 | 8,531 | 166.2 late |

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
