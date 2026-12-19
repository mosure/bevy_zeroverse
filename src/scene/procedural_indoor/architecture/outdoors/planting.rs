//! Rooted landscaping and the potted pair beneath a pergola.
use super::*;
use plants::bed::Collection;
use std::f32::consts::{PI, TAU};

mod historical;
pub(super) use historical::historical;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Pattern {
    Border,
    Drift,
    Island,
}

impl Pattern {
    fn sample(p: &Parcel) -> Self {
        match stream(p.seed, u64::from_le_bytes(*b"YardForm")).random_range(0..100) {
            0..32 => Self::Border,
            32..70 => Self::Drift,
            _ => Self::Island,
        }
    }

    /// The whole bed can sit off-centre, leaving paving and seating on either side.
    /// Stratified positions keep gaps between roots without a placement retry.
    fn sites(self, p: &Parcel, count: usize) -> [Vec2; 4] {
        let mut r = stream(p.seed, u64::from_le_bytes(*b"YardRoot"));
        let half = p.size * 0.5 - 0.22;
        let mut sites = [Vec2::ZERO; 4];
        if count == 1 {
            sites[0] = Vec2::new(r.random_range(-0.78..0.78), r.random_range(-0.78..0.78)) * half;
            return sites;
        }
        let extent = match self {
            Self::Border => Vec2::new(r.random_range(0.60..0.94), r.random_range(0.02..0.12)),
            Self::Drift => Vec2::new(r.random_range(0.61..0.94), r.random_range(0.31..0.68)),
            Self::Island => Vec2::new(r.random_range(0.43..0.83), r.random_range(0.41..0.79)),
        } * half;
        let offset =
            Vec2::new(r.random_range(-0.92..0.92), r.random_range(-0.92..0.92)) * (half - extent);
        let phase = r.random_range(-PI..PI);
        let sign = if phase < 0. { -1. } else { 1. };
        for (i, site) in sites[..count].iter_mut().enumerate() {
            let unit = if self == Self::Island {
                let angle = phase + TAU * (i as f32 + r.random_range(-0.16..0.16)) / count as f32;
                Vec2::from_angle(angle) * r.random_range(0.69..0.99)
            } else {
                let x = 2. * (i as f32 + r.random_range(0.16..0.84)) / count as f32 - 1.;
                let y = if self == Self::Drift {
                    (if i % 2 == 0 { sign } else { -sign }) * r.random_range(0.39..1.0)
                } else {
                    r.random_range(-1.0..1.0)
                };
                Vec2::new(x, y)
            };
            *site = offset + unit * extent;
        }
        sites
    }
}

pub(super) fn specimen(
    seed: u64,
    variant: u32,
    size: Vec3,
    position: Vec3,
    yaw: f32,
) -> IndoorObject {
    IndoorObject {
        kind: ObjectKind::Plant,
        id: 0,
        seed,
        variant,
        size,
        position,
        yaw,
        finish_seed: None,
        neighbor: true,
        solid: true,
        support: None,
        interaction_target: None,
        cable_path: None,
        cable_target: None,
        cable_target_socket: None,
    }
}

/// Scale the rotated crown uniformly to fit the lot and each neighbour's share
/// of the space between their roots.
fn fit(
    size: Vec3,
    yaw: f32,
    half_lot: Vec2,
    sites: &[Vec2],
    i: usize,
    specimen: Option<usize>,
) -> Vec3 {
    let at = sites[i];
    let (sin, cos) = yaw.sin_cos();
    let x = Vec2::new(cos, -sin) * (size.x * 0.5);
    let z = Vec2::new(sin, cos) * (size.z * 0.5);
    let room = (half_lot - at.abs() - 0.06) / (x.abs() + z.abs());
    let mut scale = 1_f32.min(4.5 / size.y).min(room.min_element());
    for (other, &root) in sites.iter().enumerate() {
        if other != i {
            let delta = root - at;
            let share = crown_share(i, other, specimen);
            scale = scale
                .min(share * delta.length_squared() / (x.dot(delta).abs() + z.dot(delta).abs()));
        }
    }
    size * scale
}

// An established specimen has more of the gap to a companion. The two
// shares always leave six percent between the reserved crowns.
fn crown_share(i: usize, other: usize, specimen: Option<usize>) -> f32 {
    if specimen == Some(i) {
        0.64
    } else if specimen == Some(other) {
        0.30
    } else {
        0.47
    }
}

pub(super) fn collection(scene_seed: u64) -> Collection {
    let mut r = stream(scene_seed, u64::from_le_bytes(*b"YardZone"));
    match r.random_range(0..100) {
        0..55 => Collection::Woodland,
        55..80 => Collection::Tropical,
        _ => Collection::DryGarden,
    }
}

pub(super) fn sample(scene_seed: u64, p: &Parcel) -> Vec<IndoorObject> {
    let mut count_rng = stream(p.seed, 2);
    let rotation = Quat::from_rotation_y(p.yaw);
    let origin = Vec3::new(p.center.x, ground::PATIO, p.center.y);
    if p.kind == 3 {
        let top = pergola::Program::sample(p).headroom() - 0.12;
        return (0..2)
            .map(|i| {
                let seed = count_rng.random();
                let size = Vec3::new(
                    p.size.x * 0.26,
                    count_rng.random_range(1.0..top),
                    p.size.y * 0.40,
                );
                let variant = plants::sample_species(size, &mut count_rng);
                let position = origin + rotation * Vec3::X * ((i as f32 - 0.5) * p.size.x * 0.30);
                specimen(seed, variant, size, position, p.yaw)
            })
            .collect();
    }

    let count = count_rng.random_range(1_i32..=4) as usize;
    let pattern = Pattern::sample(p);
    let sites = pattern.sites(p, count);
    let collection = collection(scene_seed);
    let mut r = stream(p.seed, u64::from_le_bytes(*b"YardGrow"));
    let canopy = r.random_bool(if p.kind == 1 { 0.68 } else { 0.46 });
    let specimens = if canopy {
        match collection {
            Collection::Woodland => &[6, 6, 10, 13][..],
            Collection::Tropical => &[1, 14, 15][..],
            Collection::DryGarden => &[8, 15][..],
        }
    } else {
        collection.specimens()
    };
    let main_species = specimens[r.random_range(0..specimens.len())];
    let companions = match collection {
        Collection::Woodland => &[4, 10, 13][..],
        _ => collection.companions(),
    };
    let dominant = r.random_range(0..count);
    let repeated = pattern == Pattern::Border && r.random_bool(0.70);
    let cohort_scale = if canopy {
        r.random_range(2.4..4.1)
    } else {
        r.random_range(1.5..3.2)
    };
    (0..count)
        .map(|i| {
            let variant = if i == dominant || repeated || r.random_bool(0.18) {
                main_species
            } else {
                companions[r.random_range(0..companions.len())]
            };
            let scale = if repeated {
                cohort_scale * r.random_range(0.86..1.15)
            } else if i == dominant {
                if canopy {
                    r.random_range(2.9..5.8)
                } else {
                    r.random_range(1.65..3.65)
                }
            } else {
                r.random_range(0.85..2.30)
            };
            let yaw = r.random_range(-PI..PI);
            let size = fit(
                plants::sample_size(variant, false, &mut r) * scale,
                yaw,
                p.size * 0.5,
                &sites[..count],
                i,
                (!repeated).then_some(dominant),
            );
            let position = origin + rotation * Vec3::new(sites[i].x, 0., sites[i].y);
            specimen(r.random(), variant, size, position, p.yaw + yaw)
        })
        .collect()
}

pub(super) fn measure(
    p: &Parcel,
    plants: &[IndoorObject],
    tree: Option<&trees::Tree>,
    out: &mut Vec<(&'static str, f32)>,
) {
    let pattern = if plants.len() == 1 {
        0.
    } else {
        match Pattern::sample(p) {
            Pattern::Border => 1.,
            Pattern::Drift => 2.,
            Pattern::Island => 3.,
        }
    };
    out.push(("exterior_planting_pattern", pattern));
    for (i, plant) in plants.iter().enumerate() {
        if let Some(tree) = tree.filter(|t| t.stem == i) {
            out.push(("exterior_rooted_plant_height_m", tree.canopy.height));
        } else {
            out.push(("exterior_rooted_plant_species", plant.variant as f32));
            out.push(("exterior_rooted_plant_height_m", plant.size.y));
        }
    }
    if plants.len() >= 3 {
        // Largest triangle of roots, relative to parcel area. Rotation and the
        // choice of the plot's long axis leave the measurement invariant.
        let mut area = 0_f32;
        for (i, a) in plants.iter().enumerate() {
            for (j, b) in plants[..i].iter().enumerate() {
                for c in &plants[..j] {
                    let ab = (b.position - a.position).xz();
                    let ac = (c.position - a.position).xz();
                    area = area.max(ab.perp_dot(ac).abs() * 0.5);
                }
            }
        }
        out.push((
            "exterior_root_triangle_area_fraction",
            area / p.size.element_product(),
        ));
    }
}

/// Reserve a planting strip in the spare area alongside a dining group.
/// Fit the entire rotated crowns into that strip, independent of the
/// smaller coping which will be cut for their roots.
pub(super) fn terrace(p: &Parcel, scene_seed: u64, occupied: Rect) -> Vec<IndoorObject> {
    let mut r = stream(p.seed, u64::from_le_bytes(*b"DineHort"));
    if !r.random_bool(0.64) {
        return Vec::new();
    }
    let half = p.size * 0.5;
    let Some((axis, side, width)) = [
        (0, -1., half.x + occupied.min.x),
        (0, 1., half.x - occupied.max.x),
        (1, -1., half.y + occupied.min.y),
        (1, 1., half.y - occupied.max.y),
    ]
    .into_iter()
    .filter(|&(_, _, width)| width > 1.15)
    .max_by(|a, b| a.2.total_cmp(&b.2)) else {
        return Vec::new();
    };
    let along = 1 - axis;
    let width = width.min(2.12);
    let mut reserve = half;
    reserve[axis] = 0.5 * width - 0.075;
    let mut centre = Vec2::ZERO;
    centre[axis] = (half[axis] - reserve[axis]) * side;
    let count = if r.random_bool(0.48) { 2 } else { 1 };
    let mut sites = [Vec2::ZERO; 2];
    let phase = r.random_range(-0.23..0.23_f32);
    for (i, at) in sites[..count].iter_mut().enumerate() {
        at[axis] = reserve[axis] * r.random_range(-0.13..0.13);
        at[along] = if count == 1 {
            r.random_range(-0.63..0.63)
        } else {
            phase + (2. * i as f32 - 1.) * r.random_range(0.22..0.48)
        } * half[along];
    }
    let group = collection(scene_seed);
    let frame = ground::Frame::new(p.center, p.yaw);
    (0..count)
        .map(|i| {
            let options = if i == 0 {
                group.specimens()
            } else {
                group.companions()
            };
            let species = options[r.random_range(0..options.len())];
            let yaw = r.random_range(-PI..PI);
            let stock = plants::sample_size(species, false, &mut r) * r.random_range(1.04..2.36);
            let size = fit(stock, yaw, reserve, &sites[..count], i, None);
            specimen(
                r.random(),
                species,
                size,
                frame.point(centre + sites[i], 0.),
                p.yaw + yaw,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests;
