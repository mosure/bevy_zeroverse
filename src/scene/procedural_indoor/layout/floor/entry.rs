//! Walk-off mats serve the fitted entry. Sample once, then fit the same product
//! to a few nearby positions without disturbing furnishing or routing streams.
use super::*;
use crate::scene::procedural_indoor::{
    architecture::doors::{DoorInstallation, DoorMechanism},
    objects::floor::rug::entry::{Stock, VERSION},
    placement::rotated_half,
};

/// The current front entry lies on +Z. Keep a physical gap to the inside lining
/// of outward-operating doors and reserve the full sweep of an inward leaf or drum.
fn inside_limit(door: &DoorInstallation) -> f32 {
    if door.program.mechanism == DoorMechanism::Revolving || door.program.swing_side < 0. {
        door.reservation().0.z
    } else {
        door.center.z - door.wall_depth * 0.5 - 0.16
    }
}

/// Only a low, loose mat on the sill's level may occupy the pedestrian approach.
/// Ordinary fixtures, door hardware, partition portals and all stair rules retain
/// their normal clearances.
pub(in super::super) fn walkable_at_entry(
    scene: &IndoorManifest,
    o: &IndoorObject,
    lo: Vec3,
    hi: Vec3,
) -> bool {
    Stock::of(o).is_some()
        && !o.solid
        && !o.neighbor
        && o.support.is_none()
        && o.size.y > 0.
        && o.size.y <= 0.012
        && scene.entry_door.as_ref().is_some_and(|door| {
            let gap = inside_limit(door) - hi.z;
            (lo.y - door.center.y).abs() < 0.001
                && (0.0..=0.28).contains(&gap)
                && (o.position.x - door.center.x).abs() <= door.width * 0.15
        })
}

pub(crate) fn installation_clear(scene: &IndoorManifest, mat: &IndoorObject) -> bool {
    let (lo, hi) = mat.bounds();
    walkable_at_entry(scene, mat, lo, hi)
        && detail_clear(scene, mat)
        && equipment::cables_clear_proposed_prop(scene, mat)
}

impl IndoorManifest {
    pub(in super::super) fn furnish_entry_mat(&mut self) {
        if let Some((mat, support)) = propose(self) {
            self.rug_supports.push(support);
            self.objects.push(mat);
        }
    }
}

fn propose(scene: &IndoorManifest) -> Option<(IndoorObject, area::RugSupport)> {
    if scene.generator_version < VERSION {
        return None;
    }
    use IndoorLayout::*;
    let chance = match scene.layout {
        GroceryStore | ClothingStore | Reception => 0.69,
        Cafe | Restaurant | Library | Showroom => 0.46,
        Hallway | PublicSuite | Gallery | ElevatorLanding => 0.27,
        Coworking | OpenOffice => 0.12,
        _ => return None,
    };
    let door = scene.entry_door.as_ref()?;
    let mut r = stream(scene.seed, u64::from_le_bytes(*b"WalkOff1"));
    if !r.random_bool(chance) {
        return None;
    }
    let stock = match r.random_range(0..100) {
        0..=49 => Stock::NeedlePunch,
        50..=71 => Stock::Coir,
        _ => Stock::Scraper,
    };
    let width = (door.width * r.random_range(0.76..1.21)).clamp(0.68, 2.65);
    let depth = if r.random_bool(0.27) {
        r.random_range(1.20..2.15)
    } else {
        r.random_range(0.53..1.20)
    };
    let gauge = match stock {
        Stock::Coir => 0.008..0.012,
        Stock::NeedlePunch => 0.004..0.0085,
        Stock::Scraper => 0.005..0.010,
    };
    let height = r.random_range(gauge.clone());
    let size = Vec3::new(width, height, depth);
    let mut mat = scene.candidate(ObjectKind::Rug, Vec3::ZERO, size, 0., &mut r);
    mat.variant = stock as u32;
    mat.solid = false;
    let limit = inside_limit(door);
    for _ in 0..4 {
        mat.size.y = height;
        mat.yaw = r.random_range(-0.075..0.075);
        let half = rotated_half(size.xz(), mat.yaw);
        let x = door.center.x + r.random_range(-0.14..0.14) * width.min(door.width);
        let z = limit - half.y - r.random_range(0.035..0.27);
        mat.position = Vec3::new(x, scene.floor_height(Vec2::new(x, z)), z);
        if installation_clear(scene, &mat) {
            // The fan and pendant installers reserved a known rise for later rugs.
            // Use low-profile stock where a thicker loose insert is directly below one.
            if mat.size.y > area::MAX_THICKNESS_M {
                let (a, b) = mat.bounds();
                if scene.objects.iter().any(|o| {
                    if !matches!(o.kind, ObjectKind::CeilingFan | ObjectKind::CeilingPendant) {
                        return false;
                    }
                    let (lo, hi) = o.bounds();
                    a.xz().cmple(hi.xz()).all() && b.xz().cmpge(lo.xz()).all()
                }) {
                    mat.size.y = area::MAX_THICKNESS_M;
                }
            }
            // Keep a low-profile insert under a low sign when the same
            // product is available in a thinner gauge. Never thin a coir
            // mat below its sampled stock range just to fit the approach.
            let mut support = area::RugSupport::from_object(&mat);
            let clearance = equipment::services::headroom_above(scene, support.min, support.max)
                - equipment::services::SUSPENDED_HEADROOM
                - support.bottom;
            if mat.size.y >= clearance {
                if clearance < gauge.start + 0.0001 {
                    continue;
                }
                mat.size.y = clearance - 0.0001;
                support = area::RugSupport::from_object(&mat);
            }
            if support.fits_without_lifting(scene) {
                return Some((mat, support));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{objects::floor::rug::entry, validation};

    fn rewind_to_mat_placement(room: &mut IndoorManifest, mat_id: usize) {
        room.objects.truncate(mat_id);
        room.rug_supports.retain(|support| support.object < mat_id);
    }

    #[test]
    fn low_header_preserves_finished_entrance_clearance() {
        // Later wayfinding draws can legitimately omit the suspended
        // sign. Keep the reported low installation and vary its height.
        let room =
            IndoorManifest::furnished_fixture(520, 8048, IndoorLayout::Reception, 0.65, 0.30)
                .unwrap();
        validation::validate_layout_for_generator(&room, 520).unwrap();
        let sign = room
            .objects
            .iter()
            .find(|o| o.kind == ObjectKind::ExitSign)
            .unwrap();
        let mat = room
            .objects
            .iter()
            .find(|o| o.kind == ObjectKind::Rug && Stock::of(o).is_some())
            .unwrap();
        let support = area::RugSupport::from_object(mat);
        assert!(support.ceiling_clear(&room));
        let mut too_thick = support.clone();
        too_thick.top += 0.002;
        assert!(!too_thick.ceiling_clear(&room));
        assert!(sign.bounds().0.y > support.top + equipment::services::SUSPENDED_HEADROOM);
        assert!(mat.size.y >= 0.004);

        let mut before = room.clone();
        rewind_to_mat_placement(&mut before, mat.id);
        before.generator_version = GENERATOR_VERSION;
        let (thin, fitted) = propose(&before).unwrap();
        assert_eq!(thin.size.y, mat.size.y);
        assert!(fitted.ceiling_clear(&before));
        before.objects[sign.id].position.y += 0.02;
        let (full, support) = propose(&before).unwrap();
        assert!(full.size.y > thin.size.y + 0.001);
        assert!(support.ceiling_clear(&before));
        before.objects[sign.id].position.y -= 0.02;
        assert!(!support.ceiling_clear(&before));
    }

    #[test]
    fn entry_mat_population_is_seeded_supported_and_clear_through_door_travel() {
        let mut styles = [0u32; 3];
        for layout in [
            IndoorLayout::Reception,
            IndoorLayout::ClothingStore,
            IndoorLayout::GroceryStore,
            IndoorLayout::Library,
            IndoorLayout::Hallway,
            IndoorLayout::Conference,
        ] {
            let mut admitted = 0;
            for seed in 0..24 {
                let density = [0.25, 0.65, 0.9][seed as usize % 3];
                let mut room = IndoorManifest::generate_with_humans(
                    seed,
                    layout,
                    density,
                    0,
                    if seed % 2 == 0 { 0.25 } else { 0. },
                )
                .unwrap();
                let mut installed = room.objects.iter().filter(|o| Stock::of(o).is_some());
                let Some(mat) = installed.next().cloned() else {
                    continue;
                };
                assert!(installed.next().is_none());
                let support_index = room
                    .rug_supports
                    .iter()
                    .position(|support| support.object == mat.id)
                    .unwrap();
                let support = &room.rug_supports[support_index];
                assert_eq!(*support, area::RugSupport::from_object(&mat));
                let stock = Stock::of(&mat).unwrap();
                let mut before = room.clone();
                rewind_to_mat_placement(&mut before, mat.id);
                let (replay, replay_support) = propose(&before).unwrap();
                assert_eq!(mat, replay);
                assert_eq!(*support, replay_support);
                let door = room.entry_door.as_ref().unwrap();
                let (lo, hi) = mat.bounds();
                assert!((lo.y - door.center.y).abs() < 0.001 && before.floor_support_clear(lo, hi));
                assert!((mat.position.x - door.center.x).abs() < 0.18 * door.width);
                assert!(
                    detail_clear(&before, &mat)
                        && equipment::cables_clear_proposed_prop(&before, &mat)
                );
                for phase in 0..=12 {
                    let mut d = door.clone();
                    d.program.opening = phase as f32 / 12.;
                    d.program.rotor_phase = phase as f32 * std::f32::consts::FRAC_PI_2 / 12.;
                    assert!(
                        d.obstacles()
                            .iter()
                            .all(|(a, b)| !lo.cmplt(*b).all() || !hi.cmpgt(*a).all()),
                        "{layout:?} {seed} {phase}"
                    );
                }
                if before.entry_approach_overlaps(lo, hi) {
                    let mut wrong = mat.clone();
                    wrong.size.y = 0.08;
                    assert!(!before.placement_clear(&wrong, 0.025));
                    wrong = mat.clone();
                    wrong.kind = ObjectKind::FloorOutlet;
                    assert!(!before.placement_clear(&wrong, 0.025));
                }
                before.generator_version = entry::VERSION - 1;
                assert!(propose(&before).is_none());
                admitted += 1;
                styles[stock as usize - Stock::NeedlePunch as usize] += 1;
                let center = mat.position.xz();
                assert!((room.floor_height(center) - hi.y).abs() < 0.00001);
                validation::validate_layout(&room).unwrap();
                validation::validate_geometry(&room).unwrap();
                if admitted == 1 {
                    let raised = &mut room.objects[mat.id];
                    raised.position.y += 0.16;
                    // Keep the contour consistent so the independent mounting check runs.
                    room.rug_supports[support_index] = area::RugSupport::from_object(raised);
                    assert!(!installation_clear(&room, &room.objects[mat.id]));
                    assert!(validation::validate_layout(&room).is_err());
                }
            }
            eprintln!("entry mats in {layout:?}: {admitted}/24");
            if matches!(
                layout,
                IndoorLayout::Reception | IndoorLayout::ClothingStore | IndoorLayout::GroceryStore
            ) {
                assert!((3..24).contains(&admitted), "{layout:?}: {admitted}");
            } else if layout == IndoorLayout::Hallway {
                assert!(admitted > 0);
            } else if layout == IndoorLayout::Conference {
                assert_eq!(admitted, 0);
            }
        }
        eprintln!("entrance mat facings (needle-punch, coir, scraper): {styles:?}");
        assert!(styles.iter().all(|&n| n >= 2));
    }

    #[test]
    #[ignore = "bounded CPU timing of completed furnishing and incremental entry work"]
    fn measure_entrance_mat_placement_and_mesh() {
        use crate::scene::procedural_indoor::objects;
        use std::{hint::black_box, time::Instant};
        let mut rooms = Vec::new();
        let start = Instant::now();
        for i in 0..64 {
            let layout = [
                IndoorLayout::GroceryStore,
                IndoorLayout::Reception,
                IndoorLayout::ClothingStore,
                IndoorLayout::Conference,
            ][i % 4];
            rooms.push(
                IndoorManifest::generate_with_humans(i as u64, layout, 0.65, 0, 0.25).unwrap(),
            );
        }
        let total = start.elapsed();
        let mats: Vec<_> = rooms
            .iter_mut()
            .filter_map(|room| {
                let mat = room
                    .objects
                    .iter()
                    .find(|o| Stock::of(o).is_some())?
                    .clone();
                rewind_to_mat_placement(room, mat.id);
                Some(mat)
            })
            .collect();
        let start = Instant::now();
        for _ in 0..40 {
            for room in &rooms {
                black_box(propose(black_box(room)));
            }
        }
        let placement = start.elapsed().as_secs_f64() / 40.;
        let start = Instant::now();
        for _ in 0..100 {
            for mat in &mats {
                black_box(objects::build_object(black_box(mat)));
            }
        }
        let meshes = start.elapsed().as_secs_f64() / 100.;
        eprintln!(
            "rooms={} mats={} full_layout_ms={:.3} placement_ms={:.3} built_mat_meshes_ms={:.3}",
            rooms.len(),
            mats.len(),
            total.as_secs_f64() * 1000.,
            placement * 1000.,
            meshes * 1000.
        );
    }
}
