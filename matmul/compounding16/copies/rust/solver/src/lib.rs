//! Pure Rust input replica search with a dynamic tier occupancy index.
mod capacity;
mod rng;
pub use capacity::{Ban, Cell, Room};
pub use rng::Mt;
mod relay;
pub use relay::{Engine, Plan, Replica};
