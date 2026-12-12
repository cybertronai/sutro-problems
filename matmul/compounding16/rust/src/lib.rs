//! Common Rust interface for Sutro 16×16 experiment workers.
mod archive;
mod ir;
pub use archive::{home, work, Archive, Fusion, Mixture, Receipt};
pub use ir::{Code, Op, Program};
use sha2::{Digest, Sha256};
pub fn sha256(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}
pub mod flow;

pub mod attribution;
