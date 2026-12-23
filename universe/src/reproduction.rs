use crate::organism::blend;
use crate::parts::{self, inter_neuron_id, ActionType, Environment as _, Genome as _, Mutation};
use crate::sensing::likeness;
use crate::{Environment, Genome, OrganismState, World};
use kernel::{EntityId, Space, Vec3, ORGANISM_RADIUS};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

const MATING_REACH: f32 = 3.0;
const RIPE: f32 = 1.5;
const BUDDING: f32 = 3.0;

pub struct Splitting;

impl parts::Reproduction for Splitting {
    fn reserve(parent: &OrganismState) -> f32 {
        RIPE * parent.genome.body().body_mass as f32
    }

    fn buds(parent: &OrganismState) -> bool {
        parent.energy >= BUDDING * parent.genome.body().body_mass as f32
    }

    fn site(parent: &OrganismState, space: &Space) -> Option<Vec3> {
        [
            Vec3::NEG_X,
            Vec3::Z,
            Vec3::NEG_Z,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::X,
        ]
        .into_iter()
        .filter(|_| Self::ripe(parent))
        .map(|local| parent.position + parent.facing.0 * local)
        .map(|position| Environment::confine(position, space.width))
        .find(|&position| !space.blocked(position, ORGANISM_RADIUS))
    }

    fn compatible(one: &Genome, other: &Genome) -> bool {
        likeness(blend(one.body()), blend(other.body())) > 0.0
    }

    fn mate(parent: &OrganismState, world: &World) -> Option<usize> {
        let mut nearest: Option<(f32, usize)> = None;
        world
            .space()
            .any_near(parent.position, MATING_REACH, |body, _, d2| {
                let EntityId::Organism(id) = body.kind else {
                    return false;
                };
                let index = world.organism_index(id).expect("indexed body");
                let other = &world.organisms()[index];
                let closer = nearest.is_none_or(|best| (d2, index) < best);
                let willing = other.life.drives[ActionType::Reproduce.index()] > 0.0;
                if id != parent.id
                    && closer
                    && willing
                    && Self::ripe(other)
                    && Self::compatible(&parent.genome, &other.genome)
                {
                    nearest = Some((d2, index));
                }
                false
            });
        nearest.map(|(_, index)| index)
    }

    fn investment(energy: f32) -> f32 {
        energy * 0.25
    }

    fn genome(
        parent: &OrganismState,
        mate: Option<&OrganismState>,
        seed: u64,
        mutation: &impl Mutation,
    ) -> Genome {
        let mut genome = parent.genome.clone();
        let mut rng = mutation_rng(seed, parent);
        if let Some(mate) = mate {
            mix(&mut genome, &mate.genome, &mut rng);
        }
        mutation.mutate(&mut genome, &mut rng);
        genome
    }
}

fn mix(genome: &mut Genome, other: &Genome, rng: &mut impl Rng) {
    let (ours, theirs) = (&mut genome.lifecycle, &other.lifecycle);
    for (ours, theirs) in [
        (&mut ours.body_mass, theirs.body_mass),
        (&mut ours.max_organism_age, theirs.max_organism_age),
    ] {
        if rng.random() {
            *ours = theirs;
        }
    }
    if rng.random() {
        ours.diet = theirs.diet;
    }
    if rng.random() {
        ours.scent = theirs.scent;
    }
    if rng.random() {
        genome.plasticity = other.plasticity.clone();
    }
    let hidden = genome.brain.inter.len();
    let mut taken = Vec::new();
    for (index, gene) in other.brain.inter.iter().enumerate().take(hidden) {
        if rng.random() {
            genome.brain.inter[index] = *gene;
            taken.push(inter_neuron_id(index as u32));
        }
    }
    for (index, &bias) in other.brain.action_biases.iter().enumerate() {
        if rng.random() {
            genome.brain.action_biases[index] = bias;
            taken.push(parts::action_neuron_id(index));
        }
    }
    let unknown = inter_neuron_id(hidden as u32);
    let known = |pre| pre < unknown;
    let edges = &mut genome.brain.edges;
    edges.retain(|edge| !taken.contains(&edge.post_neuron_id));
    let foreign = other.brain.edges.iter().copied();
    edges.extend(foreign.filter(|e| taken.contains(&e.post_neuron_id) && known(e.pre_neuron_id)));
    edges.sort_unstable_by_key(|edge| edge.key());
}

fn mutation_rng(world_seed: u64, parent: &OrganismState) -> ChaCha8Rng {
    let mut key = [0; 32];
    key[..8].copy_from_slice(b"mutation");
    key[8..16].copy_from_slice(&world_seed.to_le_bytes());
    key[16..24].copy_from_slice(&parent.id.0.to_le_bytes());
    key[24..].copy_from_slice(&parent.reproductions_count.to_le_bytes());
    ChaCha8Rng::from_seed(key)
}
