//! Paved garden seating, fitted against the planting and the space to approach a seat.
use super::*;
use crate::scene::procedural_indoor::{materials::exterior, objects::services::bench};
use rand::seq::SliceRandom;
use std::f32::consts::{FRAC_PI_2, PI};

pub(super) const FIRST_VERSION: u32 = bench::SUPPORTED_SEATS_VERSION;

/// Rotate the planting, paving and furniture together inside the original lot.
pub(super) fn patio_frame(p: &Parcel, version: u32) -> Parcel {
    let mut frame = p.clone();
    if p.kind == 2 && version >= FIRST_VERSION {
        let mut r = stream(p.seed, u64::from_le_bytes(*b"PatioRow"));
        if r.random_bool(0.38) {
            frame.yaw += FRAC_PI_2;
            frame.size = p.size.yx();
        }
        if r.random() {
            frame.yaw += PI;
        }
    }
    frame
}

pub(super) struct Seat {
    object: IndoorObject,
    /// Parcel-local bounds of both the installation and its standing space.
    reserved: Rect,
    approach: f32,
}

fn planting(p: &Parcel, bed: Option<Rect>, plants: &[IndoorObject]) -> Rect {
    let inverse = Quat::from_rotation_y(-p.yaw);
    plants
        .iter()
        .fold(bed.unwrap_or(Rect::EMPTY), |bounds, plant| {
            let center = (inverse * (plant.position - Vec3::new(p.center.x, 0., p.center.y))).xz();
            let (s, c) = (plant.yaw - p.yaw).sin_cos();
            let size = plant.size.xz() * c.abs() + plant.size.zx() * s.abs();
            bounds.union(Rect::from_center_size(center, size))
        })
}

fn fit(p: &Parcel, planted: Rect, first: Option<&Seat>, r: &mut impl Rng) -> Option<Seat> {
    let lot = Rect::from_center_size(Vec2::ZERO, p.size - 0.12);
    let requested = r.random_range(1.12_f32..2.85);
    let depth = r.random_range(0.40..0.58);
    let approach = r.random_range(0.40..0.62);
    let band = depth + approach;
    let angle = r.random_range(-0.24_f32..0.24);
    let mut edges = [Vec2::Y, Vec2::NEG_Y, Vec2::X, Vec2::NEG_X];
    edges.shuffle(r);
    for outward in edges {
        // Each strip reaches an edge of the deck. The planter rim and the full
        // canopy stay outside the reserved seat and its access space.
        let mut strip = lot;
        let axis = usize::from(outward.y != 0.);
        if !planted.is_empty() {
            if outward[axis] > 0. {
                strip.min[axis] = strip.min[axis].max(planted.max[axis] + 0.045);
            } else {
                strip.max[axis] = strip.max[axis].min(planted.min[axis] - 0.045);
            }
        }
        if strip.size()[axis] < band || strip.size()[1 - axis] < 0.96 {
            continue;
        }
        let facing = if p.kind == 3 && axis == 1 {
            // Seats parallel to a pergola screen look out of the shelter.
            Vec2::Y
        } else if r.random_bool(0.66) {
            -outward
        } else {
            outward
        };
        for tilt in [angle, 0.] {
            let yaw = facing.x.atan2(facing.y) + tilt;
            let (s, c) = tilt.sin_cos();
            let mut length = requested.min((strip.size()[1 - axis] - band * s.abs()) / c.abs());
            if s != 0. {
                length = length.min((strip.size()[axis] - band * c.abs()) / s.abs());
            }
            if length < 0.96 {
                continue;
            }
            let (sin, cos) = yaw.sin_cos();
            let forward = Vec2::new(sin, cos);
            let lateral = Vec2::new(cos, -sin);
            let half = (forward.abs() * band + lateral.abs() * length) * 0.5;
            let travel = (strip.size() - half * 2.).max(Vec2::ZERO);
            let center = strip.min + half + travel * Vec2::new(r.random(), r.random());
            let reserved = Rect::from_center_half_size(center, half);
            if first.is_some_and(|s| !reserved.intersect(s.reserved.inflate(0.08)).is_empty()) {
                continue;
            }
            let at = center - forward * (approach * 0.5);
            let rotation = Quat::from_rotation_y(p.yaw);
            // Exterior placements reserve floor space. The mesh builder samples
            // the actual seat and back heights when geometry is requested.
            let object = IndoorObject {
                kind: ObjectKind::Bench,
                id: 0,
                seed: r.random(),
                finish_seed: Some(p.seed),
                variant: bench::OUTDOOR,
                size: Vec3::new(length, r.random_range(0.68..1.02), depth),
                position: Vec3::new(p.center.x, ground::PATIO, p.center.y)
                    + rotation * Vec3::new(at.x, 0., at.y),
                yaw: p.yaw + yaw,
                solid: true,
                neighbor: true,
                support: None,
                interaction_target: None,
                cable_path: None,
                cable_target: None,
                cable_target_socket: None,
            };
            return Some(Seat {
                object,
                reserved,
                approach,
            });
        }
    }
    None
}

pub(super) fn plan(p: &Parcel, bed: Option<Rect>, plants: &[IndoorObject]) -> [Option<Seat>; 2] {
    let mut r = stream(p.seed, u64::from_le_bytes(*b"PatioSit"));
    if r.random_bool(0.12) {
        return [None, None];
    }
    let planted = planting(p, bed, plants);
    let first = fit(p, planted, None, &mut r);
    let second = if first.is_some() && p.size.element_product() > 12. && r.random_bool(0.42) {
        fit(p, planted, first.as_ref(), &mut r)
    } else {
        None
    };
    [first, second]
}

impl Seat {
    pub(super) fn build(&self, a: &mut Assembly, version: u32) {
        let mut parts = Assembly::default();
        bench::build(&mut parts, &self.object, version);
        let tf = self.object.transform();
        for ((stock, _), g) in parts.parts {
            let stock = if stock == Surface::Wood {
                Surface::WoodEdge
            } else {
                stock
            };
            let label = exterior::label(
                stock,
                "bench",
                self.object.finish_seed.unwrap_or(self.object.seed),
            );
            a.part(stock, &label)
                .append_rigid(&g, tf.rotation, tf.translation);
        }
    }

    pub(super) fn measure(&self, out: &mut Vec<(&'static str, f32)>) {
        out.extend([
            ("exterior_bench_length_m", self.object.size.x),
            ("exterior_bench_depth_m", self.object.size.z),
            ("exterior_bench_approach_m", self.approach),
        ]);
    }
}

// Reconstruct the original narrow seat from archived manifests.
pub(super) fn legacy(a: &mut Assembly, p: &Parcel) {
    for z in [-0.22, 0., 0.22] {
        box_at(
            a,
            p,
            Surface::Wood,
            "chair",
            Vec3::new(0., 0.47, p.size.y * 0.32 + z * 0.35),
            Vec3::new(p.size.x * 0.72, 0.045, 0.064),
            0.004,
        );
    }
    let supports = (p.size.x * 0.60 / 1.6).ceil().max(1.) as usize;
    for i in 0..=supports {
        let x = (i as f32 / supports as f32 - 0.5) * 0.60;
        box_at(
            a,
            p,
            Surface::Metal,
            "chair",
            Vec3::new(p.size.x * x, 0.25, p.size.y * 0.32),
            Vec3::new(0.055, 0.44, 0.32),
            0.006,
        );
    }
    box_at(
        a,
        p,
        Surface::Wood,
        "chair",
        Vec3::new(0., 0.76, p.size.y * 0.32 + 0.12),
        Vec3::new(p.size.x * 0.72, 0.27, 0.055),
        0.005,
    );
    for i in 0..=supports {
        let x = (i as f32 / supports as f32 - 0.5) * 0.60;
        box_at(
            a,
            p,
            Surface::Metal,
            "chair",
            Vec3::new(p.size.x * x, 0.60, p.size.y * 0.32 + 0.12),
            Vec3::new(0.045, 0.60, 0.045),
            0.004,
        );
    }
}

#[cfg(test)]
mod tests;
