//! Piecewise ceiling support shared by construction, camera clearance and rays.
use super::*;
use crate::scene::procedural_indoor::layout::{stream, IndoorLayout};
use rand::Rng;

// Reserve the same clear zone when drawing the roof plane and the service runs.
// Raising finished soffits afterwards can drive just one end through the roof,
// twisting a rafter or splitting a four-piece tray into disconnected returns.
pub(super) fn circulation_headroom(layout: IndoorLayout) -> Option<f32> {
    matches!(
        layout,
        IndoorLayout::ElevatorLanding | IndoorLayout::PublicSuite | IndoorLayout::Hallway
    )
    .then_some(3.10)
}

fn soffit_height(
    scene: &IndoorManifest,
    roof: f32,
    mut depth: std::ops::Range<f32>,
    r: &mut impl Rng,
) -> Option<f32> {
    if let Some(clear) = circulation_headroom(scene.layout) {
        depth.end = depth.end.min(roof - clear);
    }
    (!depth.is_empty()).then(|| roof - r.random_range(depth))
}

impl EnvelopeProgram {
    pub(super) fn sample_soffits(&mut self, scene: &IndoorManifest) {
        let Some(program) = &scene.program else {
            return;
        };
        let mut r = stream(scene.seed, 4117);
        for (index, zone) in program.zones.iter().enumerate() {
            if !r.random_bool(0.48) {
                continue;
            }
            let extent = zone.max - zone.min;
            let mut placement = stream(
                scene.seed,
                u64::from_le_bytes(*b"svc-drop").wrapping_add(index as u64),
            );
            // Service runs often track the long wall, with some cross-runs and central beams.
            let axis = if placement.random_bool(0.55) {
                usize::from(extent.y < extent.x)
            } else {
                usize::from(r.random_bool(0.5))
            };
            let mut half = extent * r.random_range(0.22..0.38);
            half[axis] = r.random_range(0.18..0.65);
            let mut center = (zone.min + zone.max) * 0.5;
            if placement.random_bool(0.70) {
                let slack = (extent * 0.5 - half - Vec2::splat(0.25)).max(Vec2::ZERO);
                let side = if placement.random_bool(0.5) { 1. } else { -1. };
                center[axis] += side * placement.random_range(0.30..0.95) * slack[axis];
                center[1 - axis] += placement.random_range(-0.65..0.65) * slack[1 - axis];
            }
            let lo = center - half;
            let hi = center + half;
            let roof = self.minimum_roof_height(scene.room_size, lo, hi);
            let Some(height) = soffit_height(scene, roof, 0.13..0.36, &mut r) else {
                continue;
            };
            if height < 2.55
                || !self.feature_clear(scene, lo, hi, 0.2)
                || !self.soffit_headroom_clear(lo, hi, height)
                || self.pillars.iter().any(|p| {
                    p.center.clamp(lo - Vec2::splat(0.4), hi + Vec2::splat(0.4)) == p.center
                })
            {
                continue;
            }
            self.soffits.push(FloorPatch {
                min: lo,
                max: hi,
                height,
            });
        }
        self.sample_trays(scene);
    }

    /// A lowered perimeter around an uncut higher field. The existing slab
    /// union builds the returns and removes internal faces; every height query
    /// (camera, furniture, rays and voxel export) sees the same raised section.
    fn sample_trays(&mut self, scene: &IndoorManifest) {
        let Some(program) = &scene.program else {
            return;
        };
        let mut r = stream(scene.seed, 7593);
        for (index, zone) in program.zones.iter().enumerate() {
            if self.soffits.len() > 8 || !r.random_bool(0.62) {
                continue;
            }
            let extent = zone.max - zone.min;
            let mut placement = stream(
                scene.seed,
                u64::from_le_bytes(*b"tray-bay").wrapping_add(index as u64),
            );
            let mut fraction = Vec2::splat(r.random_range(0.24..0.38));
            if placement.random_bool(0.75) {
                fraction[usize::from(placement.random_bool(0.5))] =
                    placement.random_range(0.17..0.43);
            }
            let half = extent * fraction;
            let mut center = (zone.min + zone.max) * 0.5;
            if placement.random_bool(0.67) {
                let slack = (extent * 0.5 - half - Vec2::splat(0.35)).max(Vec2::ZERO);
                center += slack
                    * Vec2::new(
                        placement.random_range(-0.85..0.85),
                        placement.random_range(-0.85..0.85),
                    );
            }
            if half.min_element() < 1.0 {
                continue;
            }
            let lo = center - half;
            let hi = center + half;
            if !self.feature_clear(scene, lo, hi, 0.25)
                || self.soffits.iter().any(|p| p.overlaps(lo, hi))
                || self
                    .mezzanine
                    .as_ref()
                    .is_some_and(|m| m.deck.overlaps(lo, hi))
                || self.pillars.iter().any(|p| {
                    p.center
                        .clamp(lo - Vec2::splat(p.radius), hi + Vec2::splat(p.radius))
                        == p.center
                })
            {
                continue;
            }
            let roof = self.minimum_roof_height(scene.room_size, lo, hi);
            let Some(height) = soffit_height(scene, roof, 0.14..0.42, &mut r) else {
                continue;
            };
            if height < 2.62 || !self.soffit_headroom_clear(lo, hi, height) {
                continue;
            }
            let band = half.min_element() * r.random_range(0.15..0.28);
            let mut rims = [band; 4];
            if placement.random_bool(0.62) {
                // A deeper fascia can house services on one side or a pair of facing sides.
                let side = placement.random_range(0..4);
                rims[side] =
                    (band * placement.random_range(1.3..2.2)).min(half.min_element() * 0.55);
                if placement.random_bool(0.40) {
                    rims[side ^ 1] = rims[side];
                }
            }
            let [near, far, left, right] = rims;
            // Shared ends close the four returns without overlapping solids.
            for (min, max) in [
                (lo, Vec2::new(hi.x, lo.y + near)),
                (Vec2::new(lo.x, hi.y - far), hi),
                (
                    Vec2::new(lo.x, lo.y + near),
                    Vec2::new(lo.x + left, hi.y - far),
                ),
                (
                    Vec2::new(hi.x - right, lo.y + near),
                    Vec2::new(hi.x, hi.y - far),
                ),
            ] {
                self.soffits.push(FloorPatch { min, max, height });
            }
        }
    }

    /// Lowered ceilings must clear every walking surface below them, including
    /// the stair flight and its landings. A check against the deck alone misses
    /// beams immediately in front of the upper landing. Use actual overlapping
    /// tread heights so lower steps still admit realistic ceiling articulation.
    fn soffit_headroom_clear(&self, lo: Vec2, hi: Vec2, height: f32) -> bool {
        self.floor_patches
            .iter()
            .all(|p| !p.overlaps(lo, hi) || height >= p.height + 2.3)
            && self.mezzanine.as_ref().is_none_or(|m| {
                m.deck
                    .overlaps(lo, hi)
                    .then_some(m.deck.height)
                    .into_iter()
                    .chain(m.stair_highest_in(lo, hi))
                    .all(|floor| height >= floor + 2.3)
            })
    }
}

#[cfg(test)]
#[test]
fn lowered_ceilings_clear_stairs_without_removing_the_mezzanine() {
    use crate::scene::procedural_indoor::validation::{validate_geometry, validate_layout};
    let scene =
        IndoorManifest::generate_with_humans(66_242_909, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    let e = scene.envelope.as_ref().unwrap();
    let m = e
        .mezzanine
        .as_ref()
        .expect("retain the generated mezzanine");
    validate_layout(&scene).unwrap();
    validate_geometry(&scene).unwrap();
    // Replay the deck and flight measured in the original 66242909 schematic.
    // The current generator can place the stair elsewhere in this room.
    let mut original = e.clone();
    original.floor_patches.clear();
    let flight = original.mezzanine.as_mut().unwrap();
    flight.deck = FloorPatch {
        min: Vec2::new(-3.0046332, -3.7245536),
        max: Vec2::new(0.6714511, -0.7114153),
        height: 2.9078803,
    };
    flight.stair_min = Vec2::new(-1.3246729, -0.7114153);
    flight.stair_max = Vec2::new(0.13032627, 6.0430393);
    flight.stair_axis = 1;
    flight.steps = 20;
    flight.construction = None;
    let lo = Vec2::new(-2.6564257, -0.59188634);
    let hi = Vec2::new(2.6564257, 0.59188634);
    assert!(!flight.deck.overlaps(lo, hi));
    assert_eq!(flight.stair_highest_in(lo, hi), Some(flight.deck.height));
    assert!(!original.soffit_headroom_clear(lo, hi, 4.89021));
    assert!(original.soffit_headroom_clear(lo, hi, 2.9078803 + 2.31));
    for (a, b) in m.treads() {
        assert!(!e.soffit_headroom_clear(
            a.xz() + Vec2::splat(1e-4),
            b.xz() - Vec2::splat(1e-4),
            b.y + 2.29
        ));
        assert!(e.soffit_headroom_clear(
            a.xz() + Vec2::splat(1e-4),
            b.xz() - Vec2::splat(1e-4),
            b.y + 2.31
        ));
    }
    assert_eq!(
        scene,
        IndoorManifest::generate_with_humans(66_242_909, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap()
    );
}

#[cfg(test)]
#[test]
fn raised_fields_have_four_connected_returns_and_match_the_roof_oracle() {
    let mut accepted = 0;
    let (mut offset_fields, mut wide_returns, mut independent_spans) = (0, 0, 0);
    for seed in 0..96 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        let mut envelope = scene.envelope.clone().unwrap();
        if envelope.courtyard.is_some() {
            assert!(
                envelope.soffits.is_empty(),
                "an open courtyard cannot carry an indoor tray"
            );
            continue;
        }
        envelope.soffits.clear();
        envelope.sample_trays(&scene);
        if envelope.soffits.is_empty() {
            continue;
        }
        accepted += 1;
        envelope.validate(&scene).unwrap();
        assert_eq!(envelope.soffits.len() % 4, 0);
        for ring in envelope.soffits.as_chunks::<4>().0 {
            let (lo, hi) = (ring[0].min, ring[1].max);
            let center = (lo + hi) * 0.5;
            let zone = scene
                .program
                .as_ref()
                .unwrap()
                .zone_containing(lo, hi)
                .unwrap();
            let fraction = (hi - lo) / (zone.max - zone.min);
            offset_fields += usize::from(center.distance((zone.min + zone.max) * 0.5) > 0.10);
            independent_spans += usize::from((fraction.x - fraction.y).abs() > 0.04);
            let widths = [
                ring[0].max.y - lo.y,
                hi.y - ring[1].min.y,
                ring[2].max.x - lo.x,
                hi.x - ring[3].min.x,
            ];
            wide_returns += usize::from(
                widths.into_iter().fold(0., f32::max)
                    - widths.into_iter().fold(f32::INFINITY, f32::min)
                    > 0.05,
            );
            assert_eq!(
                (ring[0].min.x, ring[0].max.x),
                (ring[1].min.x, ring[1].max.x)
            );
            for side in &ring[2..] {
                assert_eq!((side.min.y, side.max.y), (ring[0].max.y, ring[1].min.y));
            }
            assert_eq!((ring[2].min.x, ring[3].max.x), (lo.x, hi.x));
            assert!(ring[2].max.x < ring[3].min.x && ring[0].max.y < ring[1].min.y);
            assert!(envelope.ceiling_height(scene.room_size, center) > ring[0].height + 0.13);
            for p in ring {
                assert_eq!(
                    envelope.ceiling_height(scene.room_size, (p.min + p.max) * 0.5),
                    p.height
                );
            }
        }
        // Actual slab construction is also covered by the existing ray/roof
        // regression; this test guards the sampling topology and finite bounds.
    }
    assert!(
        accepted >= 8 && offset_fields >= 4 && wide_returns >= 4 && independent_spans >= 4,
        "accepted {accepted}, offset {offset_fields}, widened {wide_returns}, independent spans {independent_spans}"
    );
}

#[cfg(test)]
#[test]
fn lowered_ceiling_checks_overlapping_raised_floor_patches() {
    let mut env = IndoorManifest::generate_with_humans(
        0,
        super::super::layout::IndoorLayout::Mixed,
        0.65,
        0,
        0.,
    )
    .unwrap()
    .envelope
    .unwrap();
    env.mezzanine = None;
    env.floor_patches = vec![FloorPatch {
        min: Vec2::ZERO,
        max: Vec2::ONE,
        height: 0.48,
    }];
    let lo = Vec2::new(0.2, -2.);
    let hi = Vec2::new(0.3, 2.);
    assert!(!env.soffit_headroom_clear(lo, hi, 2.60));
    assert!(env.soffit_headroom_clear(lo, hi, 2.79));
    assert!(env.soffit_headroom_clear(lo + Vec2::X, hi + Vec2::X, 2.60));
}

#[cfg(test)]
#[test]
fn sloped_circulation_roofs_keep_the_entire_soffit_below_the_slab() {
    use crate::scene::procedural_indoor::validation;
    // A forced 3.10 m service run pierced the low end of this roof. One
    // open-web rafter crossed the kink and twisted by 2.4 mm.
    let scene = IndoorManifest::generate_with_humans(5_920_317, IndoorLayout::Mixed, 0.65, 4, 0.45)
        .unwrap();
    assert_eq!(scene.layout, IndoorLayout::Hallway);
    validation::validate_layout(&scene).unwrap();
    validation::validate_geometry(&scene).unwrap();
    let roof = scene.envelope.as_ref().unwrap();
    assert_ne!(roof.ceiling_drop, Vec2::ZERO);
    assert!(!roof.soffits.is_empty());
    let frame = scene
        .ceiling_installation
        .as_ref()
        .unwrap()
        .framing
        .as_ref()
        .unwrap();
    assert!(!frame.members.is_empty());
    for soffit in &roof.soffits {
        let low = roof.minimum_roof_height(scene.room_size, soffit.min, soffit.max);
        assert!(soffit.height >= 3.10 && low - soffit.height >= 0.12999);
    }
    let mut broken = roof.clone();
    let p = &mut broken.soffits[0];
    p.height = roof.minimum_roof_height(scene.room_size, p.min, p.max) + 0.001;
    assert_eq!(
        broken.validate(&scene).unwrap_err(),
        "invalid ceiling support patch"
    );
}

#[cfg(test)]
#[test]
fn service_runs_cover_both_perimeters_and_the_central_bay() {
    let mut scene = IndoorManifest::generate_with_humans(
        0,
        super::super::layout::IndoorLayout::OpenOffice,
        0.65,
        0,
        0.,
    )
    .unwrap();
    let mut e = scene.envelope.take().unwrap();
    scene.room_size = Vec3::new(14., 4., 9.);
    let extent = scene.room_size.xz();
    e.footprint = courtyard::corners(-extent * 0.5, extent * 0.5).to_vec();
    e.ceiling_drop = Vec2::ZERO;
    e.pillars.clear();
    e.floor_patches.clear();
    e.mezzanine = None;
    let program = scene.program.as_mut().unwrap();
    program.partitions.clear();
    program.zones.truncate(1);
    program.zones[0].min = -extent * 0.40;
    program.zones[0].max = extent * 0.40;
    let mut transverse = [0; 3];
    let mut along = [0; 2];
    for seed in 0..256 {
        scene.seed = seed;
        e.soffits.clear();
        e.sample_soffits(&scene);
        // One zone can add a single service run followed by a four-piece tray.
        if e.soffits.len() % 4 == 1 {
            let run = &e.soffits[0];
            let size = run.max - run.min;
            let axis = usize::from(size.y < size.x);
            let offset = (run.min[axis] + run.max[axis]) * 0.5;
            along[axis] += 1;
            transverse[if offset < -0.15 {
                0
            } else if offset > 0.15 {
                2
            } else {
                1
            }] += 1;
            assert!(polygon::box_inside(&e.footprint, run.min, run.max, 0.2));
        }
    }
    assert!(transverse.into_iter().all(|n| n >= 12), "{transverse:?}");
    assert!(along[0] >= 10 && along[1] > along[0], "{along:?}");
}
