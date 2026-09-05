//! Symbolic string-transformation tasks grounded in English instruction words.
//!
//! Each instance teaches ONE operation (e.g. the word "reve" meaning reverse)
//! through in-stream demonstration pairs — `reve cat tac` — then probes with
//! fresh query words (`reve dog` → emit `god`). The brain must (a) remember
//! which English instruction word is active across the whole episode, and
//! (b) execute the bound transformation character-by-character. Name bindings
//! can be fixed or scrambled per instance for copy/reverse acquisition.
//! Demonstration and scoring controls are environment semantics only.
//!
//! Operations span a difficulty ladder:
//! - `copy`  identity (k=1 causal, memory of one word-span required)
//! - `dupl`  double each character
//! - `rota`  rotate first character to the end (needs neighbor context)
//! - `cyph`  random per-instance substitution cipher (induction from demos)
//! - `reve`  reverse (anti-causal streaming: requires whole-word memory)

use crate::{mix64, Observation, SymbolicTask, Transition};
use anyhow::{bail, Result};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use types::Symbol;

pub const OP_WORDS: [&str; 5] = ["copy", "reve", "rota", "dupl", "cyph"];

const DOMAIN: u64 = 0x5359_4D43_4F4D_5055; // "SYMCOMPU"

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ProbeFeedback {
    #[default]
    Autonomous,
    TeacherForced,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum NameBindings {
    #[default]
    Fixed,
    Scrambled,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Demonstrations {
    #[default]
    Correct,
    None,
    Misleading,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ScoreBinding {
    #[default]
    Bound,
    Opposite,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SymbolicComputeConfig {
    pub ops: Vec<String>,
    pub word_len: usize,
    pub n_demos: usize,
    pub n_probes: usize,
    pub learning_passes: usize,
    pub predictive_coding: bool,
    pub probe_feedback: ProbeFeedback,
    pub bindings: NameBindings,
    pub demonstrations: Demonstrations,
    pub score_binding: ScoreBinding,
    pub distinct_words: bool,
}

impl Default for SymbolicComputeConfig {
    fn default() -> Self {
        Self {
            ops: OP_WORDS.iter().map(|s| s.to_string()).collect(),
            word_len: 4,
            n_demos: 4,
            n_probes: 2,
            learning_passes: 3,
            predictive_coding: true,
            probe_feedback: ProbeFeedback::Autonomous,
            bindings: NameBindings::Fixed,
            demonstrations: Demonstrations::Correct,
            score_binding: ScoreBinding::Bound,
            distinct_words: false,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SymbolicComputeTask {
    pub config: SymbolicComputeConfig,
}

fn op_word(name: &str) -> Vec<Symbol> {
    name.chars()
        .map(|c| Symbol::from_ascii_char(c).expect("op names are ascii"))
        .collect()
}

fn apply_op(op: &str, src: &[char], cipher: &[u8; 26]) -> String {
    match op {
        "copy" => src.iter().collect(),
        "reve" => src.iter().rev().collect(),
        "rota" => {
            let mut out = String::with_capacity(src.len());
            for c in &src[1..] {
                out.push(*c);
            }
            out.push(src[0]);
            out
        }
        "dupl" => src.iter().flat_map(|c| [*c, *c]).collect(),
        "cyph" => src
            .iter()
            .map(|c| cipher[((*c as u8) - b'a') as usize] as char)
            .collect(),
        other => unreachable!("validated op `{other}`"),
    }
}

pub struct SymbolicComputeState {
    /// Teacher-forced demonstration stream, including END terminators.
    learning: Vec<Symbol>,
    /// One token episode per scored probe.
    probes: Vec<Vec<Symbol>>,
    /// First index within a probe episode where characters are scored.
    scored_start: usize,
    position: usize,
    learning_cursor: usize,
    learning_episode_ok: bool,
    probe_index: usize,
    probe_cursor: usize,
    probe_episode_ok: bool,
    previous_action: Symbol,
}

impl SymbolicComputeState {
    fn observe_learning(&self) -> Observation {
        let symbol = if self.position == 0 {
            Symbol::End
        } else {
            self.learning[self.position - 1]
        };
        Observation {
            symbol: Some(symbol),
        }
    }

    fn observe_probe(&self, feedback: ProbeFeedback) -> Observation {
        let stream = &self.probes[self.probe_index];
        let symbol = if self.probe_cursor == 0 {
            Symbol::End
        } else if feedback == ProbeFeedback::Autonomous && self.probe_cursor > self.scored_start {
            self.previous_action
        } else {
            stream[self.probe_cursor - 1]
        };
        Observation {
            symbol: Some(symbol),
        }
    }
}

impl SymbolicComputeTask {
    fn build_instance(&self, rng: &mut ChaCha8Rng) -> SymbolicComputeState {
        let name_index = rng.random_range(0..self.config.ops.len());
        let op_name = &self.config.ops[name_index];
        let mut cipher: Vec<u8> = (b'a'..=b'z').collect();
        cipher.shuffle(rng);
        let mut cipher_arr = [0_u8; 26];
        cipher_arr.copy_from_slice(&cipher);
        let scrambled = self.config.bindings == NameBindings::Scrambled;
        let distinct = scrambled || self.config.distinct_words;
        let operation = if scrambled && rng.random_bool(0.5) {
            &self.config.ops[1 - name_index]
        } else {
            op_name
        };
        let opposite = if operation == "copy" { "reve" } else { "copy" };

        // Materialize the same draws before applying any demo/scoring control.
        // The scrambled contract requires informative demos and fresh queries.
        let mut words: Vec<Vec<char>> =
            Vec::with_capacity(self.config.n_demos + self.config.n_probes);
        for index in 0..self.config.n_demos + self.config.n_probes {
            loop {
                let word: Vec<char> = (0..self.config.word_len)
                    .map(|_| rng.random_range(b'a'..=b'z') as char)
                    .collect();
                if (distinct && words.contains(&word))
                    || (scrambled && index == 0 && word.iter().eq(word.iter().rev()))
                {
                    continue;
                }
                words.push(word);
                break;
            }
        }

        let demo_operation = if self.config.demonstrations == Demonstrations::Misleading {
            opposite
        } else {
            operation.as_str()
        };
        let query_operation = if self.config.score_binding == ScoreBinding::Opposite {
            opposite
        } else {
            operation.as_str()
        };

        // Every episode has the same instruction/input prefix length.
        let scored_start = op_name.len() + 1 + self.config.word_len + 1;
        let mut learning = Vec::new();
        let mut probes = Vec::new();
        for (index, src) in words.iter().enumerate() {
            let demo = index < self.config.n_demos;
            if demo && self.config.demonstrations == Demonstrations::None {
                continue;
            }
            let operation = if demo {
                demo_operation
            } else {
                query_operation
            };
            let target = apply_op(operation, src, &cipher_arr);
            let mut stream = op_word(op_name);
            stream.push(Symbol::Space);
            for c in src {
                stream.push(Symbol::from_ascii_char(*c).expect("lowercase"));
            }
            stream.push(Symbol::Space);
            for c in target.chars() {
                stream.push(Symbol::from_ascii_char(c).expect("lowercase"));
            }
            stream.push(Symbol::End);
            if demo {
                learning.extend(stream);
            } else {
                probes.push(stream);
            }
        }

        SymbolicComputeState {
            learning: learning.repeat(self.config.learning_passes),
            probes,
            scored_start,
            position: 0,
            learning_cursor: 0,
            learning_episode_ok: true,
            probe_index: 0,
            probe_cursor: 0,
            probe_episode_ok: true,
            previous_action: Symbol::End,
        }
    }
}

impl SymbolicTask for SymbolicComputeTask {
    type Config = SymbolicComputeConfig;
    type State = SymbolicComputeState;

    fn name(&self) -> &'static str {
        "symbolic_compute"
    }

    fn config(&self) -> Self::Config {
        self.config.clone()
    }

    fn validate(&self) -> Result<()> {
        if self.config.ops.is_empty() {
            bail!("symbolic task needs at least one operation");
        }
        for op in &self.config.ops {
            if !OP_WORDS.contains(&op.as_str()) {
                bail!("unknown operation `{op}`; valid: {OP_WORDS:?}");
            }
        }
        if self.config.word_len == 0 {
            bail!("word length must be positive");
        }
        if self.config.n_demos == 0 || self.config.n_probes == 0 {
            bail!("demos and queries must be positive");
        }
        if self.config.learning_passes == 0 {
            bail!("learning passes must be positive");
        }
        let opposite_control = self.config.demonstrations == Demonstrations::Misleading
            || self.config.score_binding == ScoreBinding::Opposite;
        let scrambled = self.config.bindings == NameBindings::Scrambled;
        let copy_reverse_pair = self.config.ops.len() == 2
            && self.config.ops.iter().any(|op| op == "copy")
            && self.config.ops.iter().any(|op| op == "reve");
        if scrambled && !copy_reverse_pair {
            bail!("scrambled bindings require --ops copy,reve");
        }
        if opposite_control
            && self
                .config
                .ops
                .iter()
                .any(|op| op != "copy" && op != "reve")
        {
            bail!("misleading demos and opposite scoring require only copy/reve operations");
        }
        if (scrambled || opposite_control) && self.config.word_len < 2 {
            bail!("copy/reverse binding controls require word length at least two");
        }
        if self.config.score_binding == ScoreBinding::Opposite
            && self.config.probe_feedback != ProbeFeedback::Autonomous
        {
            bail!("opposite scoring requires autonomous probes to preserve observations");
        }
        if self.config.bindings == NameBindings::Scrambled || self.config.distinct_words {
            let available = (0..self.config.word_len).fold(1usize, |n, _| n.saturating_mul(26));
            let requested = self
                .config
                .n_demos
                .checked_add(self.config.n_probes)
                .ok_or_else(|| anyhow::anyhow!("demo/query count overflow"))?;
            if requested > available / 2 {
                bail!("distinct demo/query words must use at most half the word space");
            }
        }
        Ok(())
    }

    fn observes_symbols(&self) -> bool {
        true
    }

    fn reveals_teaching_targets(&self) -> bool {
        true
    }

    fn uses_value_critic(&self) -> bool {
        !self.config.predictive_coding
    }

    fn action_enabled(&self, _action: Symbol) -> bool {
        true
    }

    fn max_steps_per_instance(&self) -> usize {
        if self.config.demonstrations == Demonstrations::None {
            return 0;
        }
        // Recomputed cheaply: demo episodes dominate; mirrors state size below.
        self.config.n_demos
            * (4 + 1 + self.config.word_len + 1 + self.config.word_len * 2 + 1)
            * self.config.learning_passes
    }

    fn start(&self, panel_seed: u64, instance: usize) -> Self::State {
        let mut rng = ChaCha8Rng::seed_from_u64(mix64(
            panel_seed ^ DOMAIN ^ (instance as u64).rotate_left(23),
        ));
        self.build_instance(&mut rng)
    }

    fn observe(&self, state: &Self::State) -> Observation {
        state.observe_learning()
    }

    fn step(&self, state: &mut Self::State, action: Symbol) -> Transition {
        let expected = state.learning[state.position];
        let scored = state.learning_cursor >= state.scored_start;
        let correct = action == expected;
        state.learning_episode_ok &= correct;
        state.position += 1;
        state.learning_cursor += 1;
        let trial_outcome = if expected == Symbol::End {
            Some(state.learning_episode_ok)
        } else {
            None
        };
        if expected == Symbol::End {
            state.learning_episode_ok = true;
            state.learning_cursor = 0;
        }
        Transition {
            reward: if correct { 1.0 } else { -1.0 },
            expected_action: scored.then_some(expected),
            teaching_target: Some(expected),
            success_events: 0,
            correct,
            trial_outcome,
            done: state.position >= state.learning.len(),
        }
    }

    fn probe_steps_per_instance(&self) -> usize {
        self.config.n_probes * (5 + self.config.word_len + 1 + self.config.word_len * 2 + 1)
    }

    fn begin_probe(&self, state: &mut Self::State) {
        state.probe_index = 0;
        state.probe_cursor = 0;
        state.probe_episode_ok = true;
    }

    fn probe_observe(&self, state: &Self::State) -> Observation {
        state.observe_probe(self.config.probe_feedback)
    }

    fn probe_step(&self, state: &mut Self::State, action: Symbol) -> Transition {
        let stream = &state.probes[state.probe_index];
        let expected = stream[state.probe_cursor];
        let scored = state.probe_cursor >= state.scored_start;
        let correct = action == expected;
        state.previous_action = action;
        if scored && !correct {
            state.probe_episode_ok = false;
        }
        state.probe_cursor += 1;
        let at_end = expected == Symbol::End;
        let done = at_end && state.probe_index + 1 == state.probes.len();
        let success_events = u32::from(scored && correct);
        let trial_outcome = at_end.then_some(state.probe_episode_ok);
        if at_end && !done {
            state.probe_index += 1;
            state.probe_cursor = 0;
            state.probe_episode_ok = true;
        }
        Transition {
            reward: if correct { 1.0 } else { -1.0 },
            expected_action: scored.then_some(expected),
            // The prefix is naturally emitted as the next observation. No
            // answer label is ever supplied for learning during the probe.
            teaching_target: (!scored).then_some(expected),
            success_events,
            correct,
            trial_outcome,
            done,
        }
    }
}
