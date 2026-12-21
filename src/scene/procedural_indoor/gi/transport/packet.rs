//! Four independent shadow tests with the scalar Moller-Trumbore arithmetic.
//! This only answers boolean occlusion; closest-hit order and UVs stay scalar.
use super::{TransportTriangle, Vec3};
use bevy::prelude::Vec4;

pub(super) fn occluded(
    triangles: &[TransportTriangle; 4],
    origin: Vec3,
    direction: Vec3,
    max: f32,
) -> bool {
    let ab = [
        Vec4::from_array(triangles.map(|t| t.ab.x)),
        Vec4::from_array(triangles.map(|t| t.ab.y)),
        Vec4::from_array(triangles.map(|t| t.ab.z)),
    ];
    let ac = [
        Vec4::from_array(triangles.map(|t| t.ac.x)),
        Vec4::from_array(triangles.map(|t| t.ac.y)),
        Vec4::from_array(triangles.map(|t| t.ac.z)),
    ];
    let a = [
        Vec4::from_array(triangles.map(|t| t.a.x)),
        Vec4::from_array(triangles.map(|t| t.a.y)),
        Vec4::from_array(triangles.map(|t| t.a.z)),
    ];
    super::super::packet::Geometry { a, ab, ac }
        .intersect::<true>(origin.to_array().map(Vec4::splat), direction, max)
        .mask
        != 0
}

#[cfg(test)]
mod tests;
