//! Upright growth in a finite pot opening. Only the part of a shoot above
//! the rim can use the full canopy reserve. The same plants can grow in beds.
use super::*;
mod bamboo;
mod sword;
pub(in crate::scene::procedural_indoor) use bamboo::Bamboo;
pub(in crate::scene::procedural_indoor) use sword::Sword;
#[cfg(test)]
mod tests;
