//! Room installations attached to real backing. Electrical/life-safety fixtures
//! are fitted after furniture, before occupants; nothing is placed across glazing.
use super::*;

mod devices;
mod exits;
mod extinguishers;
mod microphones;
mod suspended;
use crate::scene::procedural_indoor::{architecture, objects::equipment::signals};

pub(crate) const INSTALLATION_GAP: f32 = 0.025;

pub(crate) fn is_wall_service(o: &IndoorObject) -> bool {
    matches!(
        o.kind,
        ObjectKind::ExitSign
            | ObjectKind::FireExtinguisher
            | ObjectKind::FireAlarm
            | ObjectKind::FireDetector
            | ObjectKind::SecurityCamera
            | ObjectKind::WirelessAccessPoint
            | ObjectKind::CeilingMicrophoneArray
            | ObjectKind::FirePullStation
            | ObjectKind::StringLights
    ) || (o.kind == ObjectKind::Speaker && o.support.is_none() && !o.solid)
}

#[cfg(test)]
pub(crate) fn mounted_clear(scene: &IndoorManifest, o: &IndoorObject) -> bool {
    mounted_clear_against(scene, o, &scene.camera_obstacles())
}

pub(crate) fn mounted_clear_against(
    scene: &IndoorManifest,
    o: &IndoorObject,
    structure: &[(Vec3, Vec3)],
) -> bool {
    if o.solid || o.neighbor || o.support.is_some() {
        return false;
    }
    let mounted = match o.kind {
        ObjectKind::ExitSign => exits::mounted(scene, o),
        ObjectKind::FireExtinguisher => extinguishers::mounted(scene, o, structure),
        ObjectKind::FireDetector => suspended::detector_mounted(scene, o),
        ObjectKind::SecurityCamera
        | ObjectKind::WirelessAccessPoint
        | ObjectKind::CeilingMicrophoneArray => devices::mounted(scene, o),
        ObjectKind::FirePullStation => pull_mounted(scene, o),
        ObjectKind::StringLights if signals::strings::suspended(o) => {
            suspended::string_mounted(scene, o)
        }
        _ => scene.wall_attachment_clear(o),
    };
    if !mounted {
        return false;
    }
    // Match the existing fan/pendant reservation margin in both directions.
    // A late service must not invalidate an already accepted fixture (seed 66).
    let overlaps = |lo: Vec3, hi: Vec3, a: Vec3, b: Vec3| {
        lo.cmplt(b + Vec3::splat(INSTALLATION_GAP)).all()
            && hi.cmpgt(a - Vec3::splat(INSTALLATION_GAP)).all()
    };
    let (lo, hi) = clearance_bounds(o);
    let bounds = (lo, hi);
    let segments;
    let reservations = if o.kind == ObjectKind::StringLights {
        segments = o.obstacle_bounds().collect::<Vec<_>>();
        segments.as_slice()
    } else {
        std::slice::from_ref(&bounds)
    };
    if reservations.iter().any(|&(lo, hi)| {
        structure
            .iter()
            .copied()
            .chain(scene.humans.iter().map(|h| h.bounds()))
            .any(|(a, b)| overlaps(lo, hi, a, b))
    }) {
        return false;
    }
    !scene.objects.iter().filter(|p| p.id != o.id).any(|p| {
        if scene.generator_version
            >= crate::scene::procedural_indoor::objects::equipment::conferencing::VERSION
            && matches!(
                p.kind,
                ObjectKind::CeilingMicrophoneArray
                    | ObjectKind::WirelessAccessPoint
                    | ObjectKind::VideoBar
                    | ObjectKind::ConferenceCamera
            )
        {
            let (a, b) = clearance_bounds(p);
            return reservations.iter().any(|&(lo, hi)| overlaps(lo, hi, a, b));
        }
        let (a, b) = p.bounds();
        overlaps(lo, hi, a, b)
            && p.obstacle_bounds()
                .any(|(a, b)| reservations.iter().any(|&(lo, hi)| overlaps(lo, hi, a, b)))
    })
}

// Keep the air immediately below acoustic/radio faces clear, in both insertion
// orders. Camera clearance queries and geometric annotations use only the mesh bounds.
fn clearance_bounds(o: &IndoorObject) -> (Vec3, Vec3) {
    let (lo, hi) = o.bounds();
    match o.kind {
        ObjectKind::WirelessAccessPoint | ObjectKind::CeilingMicrophoneArray => (
            lo - Vec3::new(0.05, 0.50, 0.05),
            hi + Vec3::new(0.05, 0., 0.05),
        ),
        ObjectKind::VideoBar | ObjectKind::ConferenceCamera => {
            (lo - Vec3::splat(0.010), hi + Vec3::splat(0.010))
        }
        _ => (lo, hi),
    }
}

/// Manual controls belong beside the actual exit at reachable height. The rear
/// partition has independent glazing, so test its real aperture/frame extents.
fn pull_mounted(scene: &IndoorManifest, o: &IndoorObject) -> bool {
    let Some(door) = &scene.entry_door else {
        return false;
    };
    if o.position.xz().distance(door.center.xz()) > 2.2 {
        return false;
    }
    let reachable = if o.variant & signals::fire::FITTED_STATION != 0 {
        let p = signals::fire::program(o);
        p.reachable(o.position.y + p.actuator_y(o.size.y) - scene.floor_height(o.position.xz()))
    } else {
        (0.95..1.4).contains(&o.position.y)
    };
    if !reachable {
        return false;
    }
    scene.entry_wall_attachment_clear(o) || scene.wall_attachment_clear(o)
}

impl IndoorManifest {
    pub(in super::super::super) fn furnish_exit_signs(&mut self, structure: &[(Vec3, Vec3)]) {
        exits::furnish(
            self,
            &mut sampling::Domain::ExitSigns.rng(self.seed),
            structure,
        );
    }

    pub(in super::super::super) fn furnish_wall_service(
        &mut self,
        kind: ObjectKind,
        structure: &[(Vec3, Vec3)],
    ) {
        let domain = match kind {
            ObjectKind::FireAlarm => sampling::Domain::Alarms,
            ObjectKind::Speaker => sampling::Domain::Speakers,
            _ => unreachable!("not a wall service"),
        };
        let mut product = domain.rng(self.seed);
        let meeting = self.generator_version
            >= crate::scene::procedural_indoor::objects::equipment::conferencing::VERSION
            && matches!(
                self.layout,
                IndoorLayout::Conference
                    | IndoorLayout::Training
                    | IndoorLayout::Classroom
                    | IndoorLayout::LectureHall
            );
        if kind == ObjectKind::Speaker && !product.random_bool(if meeting { 0.86 } else { 0.72 }) {
            return;
        }
        let count = if kind == ObjectKind::Speaker {
            product.random_range(1..=3)
        } else {
            1
        };
        // Matched speakers are an intentional installation. Neither their
        // product nor the alarm changes when an unrelated exit sign retries.
        let size = if kind == ObjectKind::FireAlarm {
            Vec3::new(
                product.random_range(0.10..0.18),
                product.random_range(0.13..0.24),
                product.random_range(0.035..0.07),
            )
        } else if product.random_bool(if meeting { 0.54 } else { 0.35 }) {
            Vec3::new(
                product.random_range(0.50..1.10),
                product.random_range(0.09..0.18),
                product.random_range(0.07..0.13),
            )
        } else {
            Vec3::new(
                product.random_range(0.14..0.32),
                product.random_range(0.23..0.65),
                product.random_range(0.10..0.25),
            )
        };
        let mut model = self.candidate(kind, Vec3::ZERO, size, 0., &mut product);
        model.solid = false;
        if kind == ObjectKind::FireAlarm {
            model.variant = product.random_range(0..4);
            if model.variant == 3 {
                model.size.y = model.size.x;
            }
        }
        for ordinal in 0..count {
            let mut r = domain.proposal(self.seed, ordinal);
            for _ in 0..16 {
                let (tf, span) = self.attachment_wall(&mut r);
                if size.x + 0.25 >= span {
                    continue;
                }
                let x = r.random_range((-span + size.x) * 0.5 + 0.10..(span - size.x) * 0.5 - 0.10);
                let mut o = model.clone();
                o.id = self.objects.len();
                o.yaw = tf.rotation.to_euler(EulerRot::YXZ).0;
                let mounting = super::super::super::objects::wall::mount_offset(&o)
                    .expect("wall service has a mounting plane");
                o.position = tf.transform_point(Vec3::new(x, 0., mounting));
                let floor = self.floor_height(o.position.xz());
                let roof = self.ceiling_height(o.position.xz());
                let high = (floor + 2.15).min(roof - o.size.y - 0.28);
                let low = (floor + 1.80).min(high - 0.05).max(floor + 1.55);
                if high <= low {
                    continue;
                }
                // Sample the feasible interval; clamping used to stack fixtures
                // at exactly roof - height - 0.28 under lower ceilings.
                o.position.y = r.random_range(low..high);
                if mounted_clear_against(self, &o, structure) {
                    self.objects.push(o);
                    break;
                }
            }
        }
    }
    pub(in super::super::super) fn furnish_pull_station(&mut self, structure: &[(Vec3, Vec3)]) {
        let Some(door) = self.entry_door.clone() else {
            return;
        };
        let mut r = sampling::Domain::PullStations.rng(self.seed);
        let (variant, size, height) = signals::fire::station_stock(&mut r);
        let mut o = self.candidate(ObjectKind::FirePullStation, Vec3::ZERO, size, 0., &mut r);
        o.variant = variant;
        o.solid = false;
        let control_y = signals::fire::program(&o).actuator_y(size.y);
        for i in 0..32 {
            let (position, yaw) = if i < 20 {
                (
                    Vec3::new(
                        door.center.x
                            + if i % 2 == 0 { 1. } else { -1. }
                                * (door.width * 0.5 + r.random_range(0.18..0.95)),
                        0.,
                        door.center.z - size.z * 0.5 - 0.001,
                    ),
                    PI,
                )
            } else {
                let (tf, span) = self.attachment_wall(&mut r);
                (
                    tf.transform_point(Vec3::new(
                        r.random_range(-0.40..0.40) * span,
                        0.,
                        size.z * 0.5 + 0.001,
                    )),
                    tf.rotation.to_euler(EulerRot::YXZ).0,
                )
            };
            o.position = position.with_y(self.floor_height(position.xz()) + height - control_y);
            o.yaw = yaw;
            if mounted_clear_against(self, &o, structure) {
                self.objects.push(o);
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn manual_stations_follow_the_finished_floor_when_the_exit_landing_changes_level() {
        use crate::scene::procedural_indoor::envelope::FloorPatch;
        let mut checked = [0; 2];
        for seed in 0..24 {
            let mut scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Hallway, 0.65, 0, 0.)
                    .unwrap();
            let Some(o) = scene
                .objects
                .iter()
                .find(|o| o.kind == ObjectKind::FirePullStation)
                .cloned()
            else {
                continue;
            };
            let point = o.position.xz();
            let floor = scene.floor_height(point);
            let patch = FloorPatch {
                min: point - Vec2::splat(0.6),
                max: point + Vec2::splat(0.6),
                height: floor,
            };
            scene
                .envelope
                .as_mut()
                .unwrap()
                .floor_patches
                .insert(0, patch);
            for (i, delta) in [-0.48, 0.48].into_iter().enumerate() {
                scene.envelope.as_mut().unwrap().floor_patches[0].height = floor + delta;
                assert!(!pull_mounted(&scene, &o));
                let mut shifted = o.clone();
                shifted.position.y += delta;
                if pull_mounted(&scene, &shifted) {
                    checked[i] += 1;
                }
            }
        }
        assert!(
            checked.iter().all(|&n| n >= 6),
            "reachable on lowered and raised landings: {checked:?}"
        );
    }

    #[test]
    fn room_services_and_area_rugs_have_real_mounts_support_and_diverse_coverage() {
        let started = std::time::Instant::now();
        let mut distribution = std::collections::BTreeMap::<String, usize>::new();
        let mut counts = std::collections::BTreeMap::<String, usize>::new();
        let mut supported = 0;
        let mut supported_kinds = std::collections::BTreeMap::<String, usize>::new();
        let mut rugs = 0;
        let mut max_rug_area = 0_f32;
        let mut sample_seeds = std::collections::BTreeMap::<String, u64>::new();
        // Optional furniture-bearing rugs need a broader cohort than frequent
        // wall services after the continuous furnishing/scale expansion.
        const ROOMS: u64 = 512;
        for seed in 0..ROOMS {
            let scene =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.7, 0, 0.25)
                    .unwrap();
            crate::scene::procedural_indoor::validation::validate_layout(&scene)
                .unwrap_or_else(|e| panic!("{seed}: {e}"));
            let mut practical_runs = 0;
            let mut first_detector: Option<&IndoorObject> = None;
            for o in &scene.objects {
                if matches!(
                    o.kind,
                    ObjectKind::ExitSign
                        | ObjectKind::FireAlarm
                        | ObjectKind::FireDetector
                        | ObjectKind::FirePullStation
                        | ObjectKind::StringLights
                ) || (o.kind == ObjectKind::Speaker && o.support.is_none() && !o.solid)
                {
                    assert!(mounted_clear(&scene, o), "{seed} {:?}", o.kind);
                    let name = format!("{:?}", o.kind);
                    *counts.entry(name.clone()).or_default() += 1;
                    sample_seeds.entry(name).or_insert(seed);
                    let a = super::super::super::super::objects::build_object(o);
                    super::super::super::super::objects::audit::check(o, &a).unwrap();
                    if o.kind == ObjectKind::ExitSign {
                        let p = signals::exit::parameters(o);
                        for value in [
                            format!("exit_mount_{:?}", p.mount),
                            format!("exit_legend_{:?}", p.legend),
                        ] {
                            *distribution.entry(value.clone()).or_default() += 1;
                            sample_seeds.entry(value).or_insert(seed);
                        }
                        let mut floating = o.clone();
                        if p.mount == signals::exit::ExitMount::Wall {
                            floating.position.z -= 0.1;
                        } else {
                            floating.position.y -= 0.1;
                        }
                        assert!(!mounted_clear(&scene, &floating));
                    }
                    if o.kind == ObjectKind::StringLights {
                        let p = signals::string_program(o);
                        if p.practical {
                            practical_runs += 1;
                            assert!(practical_runs <= 1 && p.bulbs <= 4);
                        }
                        for key in [
                            if p.practical {
                                "practical"
                            } else {
                                "micro_led"
                            },
                            if p.clipped { "clipped" } else { "pendant_drop" },
                        ] {
                            *distribution.entry(key.into()).or_default() += 1;
                            sample_seeds.entry(key.into()).or_insert(seed);
                        }
                        sample_seeds
                            .entry(format!("string_shape_{}", p.shape))
                            .or_insert(seed);
                        let mode = if p.suspended { "suspended" } else { "wall" };
                        *distribution.entry(mode.into()).or_default() += 1;
                        sample_seeds.entry(mode.into()).or_insert(seed);
                        *distribution
                            .entry(format!("palette_{}_colors", p.color_count()))
                            .or_default() += 1;
                        *distribution.entry(format!("{}_bays", p.bays)).or_default() += 1;
                        *distribution
                            .entry(format!("bulb_shape_{}", p.shape))
                            .or_default() += 1;
                        if p.suspended {
                            let mut floating = o.clone();
                            floating.position.y -= 0.1;
                            assert!(!mounted_clear(&scene, &floating));
                            // A new object on an actual cable segment must fail,
                            // while empty air under the strand remains available.
                            let (lo, hi) = o.obstacle_bounds().next().unwrap();
                            let mut blocked = scene.clone();
                            let mut blocker = super::super::super::super::objects::audit::fixture(
                                ObjectKind::StorageBox,
                                0,
                            );
                            blocker.id = blocked.objects.len();
                            blocker.size = Vec3::splat(0.05);
                            blocker.position = (lo + hi) * 0.5 - Vec3::Y * 0.025;
                            blocked.objects.push(blocker);
                            assert!(!mounted_clear(&blocked, o));
                        }
                    }
                    if matches!(
                        o.kind,
                        ObjectKind::FireAlarm
                            | ObjectKind::FireDetector
                            | ObjectKind::FirePullStation
                    ) {
                        let p = signals::fire::program(o);
                        *distribution
                            .entry(format!("{:?}_style_{}", o.kind, p.style))
                            .or_default() += 1;
                        *distribution
                            .entry(format!("body_finish_{}", p.finish))
                            .or_default() += 1;
                    }
                    if o.kind == ObjectKind::FireDetector {
                        if let Some(mate) = first_detector {
                            assert!(o.position.xz().distance(mate.position.xz()) >= 2.);
                            if o.seed == mate.seed {
                                assert_eq!((o.size, o.variant), (mate.size, mate.variant));
                                assert_ne!(o.id, mate.id);
                            }
                        }
                        first_detector = Some(o);
                        let mut floating = o.clone();
                        floating.position.y -= 0.1;
                        assert!(!mounted_clear(&scene, &floating));
                    }
                }
            }
            for rug in &scene.rug_supports {
                rugs += 1;
                let o = &scene.objects[rug.object];
                max_rug_area = max_rug_area.max(o.size.x * o.size.z);
                sample_seeds.entry("AreaRug".into()).or_insert(seed);
                assert!(super::super::super::floor::detail_clear(&scene, o));
                for other in scene.objects.iter().filter(|o| {
                    o.solid
                        && (o.position.y - rug.top).abs() < 0.001
                        && rug.contains(o.position.xz())
                }) {
                    assert!(rug.supports(other.bounds().0, other.bounds().1));
                    assert!(scene.floor_support_clear(other.bounds().0, other.bounds().1));
                    supported += 1;
                    *supported_kinds
                        .entry(format!("{:?}", other.kind))
                        .or_default() += 1;
                }
            }
            if seed < 4 {
                assert_eq!(
                    scene,
                    IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.7, 0, 0.25)
                        .unwrap()
                );
            }
        }
        println!(
            "room services audit: {}",
            serde_json::json!({"rooms":ROOMS,"counts":counts,"area_rugs":rugs,"supported_furniture":supported,"supported_kinds":supported_kinds,"max_rug_area_m2":max_rug_area,"sample_seeds":sample_seeds,"distributions":distribution,"elapsed_s":started.elapsed().as_secs_f64()})
        );
        for kind in [
            "ExitSign",
            "FireAlarm",
            "FireDetector",
            "FirePullStation",
            "Speaker",
            "StringLights",
        ] {
            assert!(
                counts.get(kind).copied().unwrap_or(0) > 3,
                "{kind}: {counts:?}"
            );
        }
        for mount in ["Wall", "CeilingCanopy", "PendantRods", "PendantCables"] {
            assert!(
                distribution
                    .get(&format!("exit_mount_{mount}"))
                    .copied()
                    .unwrap_or(0)
                    >= 2,
                "{distribution:?}"
            );
        }
        for legend in ["EuropeanPictogram", "AmericanRed", "AmericanGreen"] {
            assert!(
                distribution
                    .get(&format!("exit_legend_{legend}"))
                    .copied()
                    .unwrap_or(0)
                    >= 5,
                "{distribution:?}"
            );
        }
        assert!(supported > 3 && max_rug_area > 5.);
        for key in [
            "practical",
            "micro_led",
            "clipped",
            "pendant_drop",
            "bulb_shape_4",
        ] {
            assert!(
                distribution.get(key).copied().unwrap_or(0) > 3,
                "{distribution:?}"
            );
        }
        assert!(distribution.get("suspended").copied().unwrap_or(0) > 3);
        assert!(distribution.get("wall").copied().unwrap_or(0) > 3);
        assert!(distribution
            .keys()
            .any(|k| k.starts_with("palette_") && k != "palette_1_colors"));
    }
}
