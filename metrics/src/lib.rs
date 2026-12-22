//! Shared ecology statistics for the CLI, server and parameter sweeps.
//! The ledger tracks living individuals. Reporting windows pool events
//! observed during the window and cohorts that reached their follow-up date.

pub mod ingest;
pub mod intervals;
pub mod ledger;
pub mod schema;
pub mod scorecard;
pub mod stats;

pub use ingest::{ingest_tick, register_existing, register_founders};
pub use intervals::{Counts, IntervalMetrics, IntervalSeries, Outcomes, SURVIVAL_AGE};
pub use ledger::{Ledger, OrganismEntry};
pub use schema::{OrganismLifetimeRow, OrganismOrigin, DESCENDANT_CODE};
pub use scorecard::{compute_scorecard, Scorecard};
pub use stats::{mean_f64, mean_option, mean_round_u32};
