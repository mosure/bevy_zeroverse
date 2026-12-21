//! Room installations attached to real backing. Electrical/life-safety fixtures
//! are fitted after furniture, before occupants; nothing is placed across glazing.
use super::*;

mod devices;
mod exits;
mod extinguishers;
mod microphones;
mod stations;
mod suspended;
mod wall_audio;
use crate::scene::procedural_indoor::{architecture, objects::equipment::signals};

pub(crate) const INSTALLATION_GAP: f32 = 0.025;
/// Measured from the finished surface, including loose floor coverings.
pub(in crate::scene::procedural_indoor::layout) const SUSPENDED_HEADROOM: f32 = 2.12;

/// A return beside the door can have standing room but be hidden by a
/// cabinet across the aisle. Keep the first accessible site in reserve
/// while trying the remaining positions on the existing proposal budget.
fn prefer_visible(
    scene: &IndoorManifest,
    control: &IndoorObject,
    fallback: &mut Option<IndoorObject>,
) -> bool {
    if !scene.blocked_front(control) {
        return true;
    }
    fallback.get_or_insert_with(|| control.clone());
    false
}

/// Wall services are placed before floor finishes. Limit a later covering
/// against the same suspended bodies as the final placement check. A wall
/// plaque has no overhead span, and a festoon's low point is local to a span.
pub(in crate::scene::procedural_indoor::layout) fn headroom_above(
    scene: &IndoorManifest,
    min: Vec2,
    max: Vec2,
) -> f32 {
    let mut lowest = f32::INFINITY;
    for o in &scene.objects {
        let intersects =
            |(lo, hi): (Vec3, Vec3)| min.cmplt(hi.xz()).all() && max.cmpgt(lo.xz()).all();
        match o.kind {
            ObjectKind::ExitSign if signals::exit::mount(o) != signals::exit::ExitMount::Wall => {
                let bounds = o.bounds();
                if intersects(bounds) {
                    lowest = lowest.min(bounds.0.y);
                }
            }
            ObjectKind::StringLights
                if signals::strings::suspended(o) && intersects(o.bounds()) =>
            {
                for (lo, hi) in o.obstacle_bounds() {
                    if intersects((lo, hi)) {
                        lowest = lowest.min(lo.y);
                    }
                }
            }
            _ => {}
        }
    }
    lowest
}
pub(in crate::scene::procedural_indoor::layout) use signals::ENTRY_APPROACH_VERSION;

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

/// Some installations need space beyond their mesh. Use the same list for
/// final adjustments to people, their seats and belongings. In particular,
/// a thermostat reserves floor space but has its own mounting rules.
pub(crate) fn reserves_access(o: &IndoorObject) -> bool {
    matches!(
        o.kind,
        ObjectKind::Thermostat
            | ObjectKind::CeilingFan
            | ObjectKind::ConferenceCamera
            | ObjectKind::VideoBar
    ) || is_wall_service(o)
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
    let margin = if o.kind == ObjectKind::StringLights && o.variant == signals::strings::FESTOON {
        crate::scene::procedural_indoor::objects::tables::bistro::CANOPY_CLEARANCE
    } else {
        INSTALLATION_GAP
    };
    let overlaps = |lo: Vec3, hi: Vec3, a: Vec3, b: Vec3| {
        lo.cmplt(b + margin).all() && hi.cmpgt(a - margin).all()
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

/// Apply the same mounting margin to later props, chairs and changes of pose.
/// The reserved space can extend beyond a device's physical case.
pub(crate) fn clears_installation(
    scene: &IndoorManifest,
    o: &IndoorObject,
    (lo, hi): (Vec3, Vec3),
) -> bool {
    let gap = Vec3::splat(INSTALLATION_GAP);
    let free = |(a, b): (Vec3, Vec3)| !(lo.cmplt(b + gap).all() && hi.cmpgt(a - gap).all());
    match o.kind {
        ObjectKind::Thermostat => scene.clears_thermostat_access(o, (lo, hi)),
        ObjectKind::CeilingFan | ObjectKind::StringLights => o.obstacle_bounds().all(free),
        ObjectKind::ConferenceCamera | ObjectKind::VideoBar => {
            av_clears_person(o.bounds(), (lo, hi))
        }
        _ => free(clearance_bounds(o)),
    }
}

pub(crate) fn clears_moved_furniture(
    scene: &IndoorManifest,
    installation: &IndoorObject,
    moved: &IndoorObject,
    bounds: (Vec3, Vec3),
) -> bool {
    clears_installation(scene, installation, bounds)
        && (installation.kind != ObjectKind::FireExtinguisher
            || !extinguishers::blocks_approach(extinguishers::approach(scene, installation), moved))
}

pub(crate) fn av_clears_person((lo, hi): (Vec3, Vec3), (a, b): (Vec3, Vec3)) -> bool {
    let gap = Vec3::splat(0.035);
    !(lo.cmplt(b + gap).all() && hi.cmpgt(a - gap).all())
}

/// Manual controls belong beside the actual exit at reachable height. The rear
/// partition has independent glazing, so test its real aperture/frame extents.
fn pull_mounted(scene: &IndoorManifest, o: &IndoorObject) -> bool {
    let Some(door) = &scene.entry_door else {
        return false;
    };
    if o.position.xz().distance(door.center.xz()) > stations::RADIUS {
        return false;
    }
    if let Some(roof) = scene.envelope.as_ref().and_then(|e| e.courtyard) {
        let (lo, hi) = o.bounds();
        if roof.overlaps(lo.xz(), hi.xz()) {
            return false;
        }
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
    // Older manifests also tried the generic perimeter after a rejected entry pier.
    (scene.generator_version < ENTRY_APPROACH_VERSION && scene.entry_wall_attachment_clear(o))
        || scene.wall_attachment_clear(o)
}

impl IndoorManifest {
    pub(in super::super::super) fn furnish_exit_signs(&mut self, structure: &[(Vec3, Vec3)]) {
        exits::furnish(
            self,
            &mut sampling::Domain::ExitSigns.rng(self.seed),
            structure,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_screened_but_reachable_site_stays_available_if_no_better_mount_fits() {
        use crate::scene::procedural_indoor::objects::audit::fixture;
        let mut scene =
            IndoorManifest::generate_with_humans(35, IndoorLayout::Hallway, 0.55, 0, 0.).unwrap();
        let mut bank = fixture(ObjectKind::Locker, 1);
        bank.size = Vec3::new(1., 1.96, 0.4);
        bank.position = Vec3::Z * 0.91;
        bank.id = 0;
        scene.objects = vec![bank];
        for kind in [ObjectKind::FirePullStation, ObjectKind::FireExtinguisher] {
            let mut proposed = fixture(kind, 2);
            proposed.id = 1;
            proposed.position = Vec3::Y;
            let mut spare = None;
            let first = proposed.clone();
            for x in [0., 0.16, -0.14] {
                proposed.position.x = x;
                assert!(!prefer_visible(&scene, &proposed, &mut spare));
            }
            proposed.position.x = 1.4;
            assert!(prefer_visible(&scene, &proposed, &mut spare));
            assert_eq!(spare, Some(first));
        }
    }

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
        let mut jambs = [0_usize; 2];
        let mut returns = 0;
        let mut oblique = [0; 2];
        let mut lateral = 0;
        let mut supported = 0;
        let mut supported_kinds = std::collections::BTreeMap::<String, usize>::new();
        let mut rugs = 0;
        let mut max_rug_area = 0_f32;
        let mut sample_seeds = std::collections::BTreeMap::<String, u64>::new();
        // Optional furniture-bearing rugs need a broader cohort than frequent
        // wall services after the continuous furnishing/scale expansion.
        // Manual stations now appear at a subset of entrances. Keep the
        // sample of actual fitted jambs large enough to check both hands.
        const ROOMS: u64 = 1024;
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
                    if o.kind == ObjectKind::FirePullStation {
                        let door = scene.entry_door.as_ref().unwrap();
                        if o.yaw.sin().abs() > 0.5 {
                            returns += 1;
                        } else {
                            jambs[usize::from(o.position.x > door.center.x)] += 1;
                        }
                    }
                    if o.kind == ObjectKind::ExitSign {
                        let door = scene.entry_door.as_ref().unwrap();
                        assert!(o.position.y - door.height < 1.35, "high sign: {seed}");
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
                            assert!((o.yaw - PI).abs() < 1e-5);
                            floating.position.z -= 0.1;
                        } else {
                            if o.yaw.cos().abs() < 1e-5 {
                                lateral += 1;
                            } else if o.yaw.sin().abs() > 0.1 {
                                oblique[usize::from(o.yaw > PI)] += 1;
                            }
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
        let total = jambs.iter().sum::<usize>();
        assert!(
            total > 240 && jambs.iter().all(|n| n * 10 > total * 4),
            "{jambs:?}"
        );
        assert!(
            returns > 0 && lateral > 0 && oblique.iter().all(|&n| n > 0),
            "returns {returns}, lateral {lateral}, oblique {oblique:?}"
        );
        println!(
            "room services audit: {}",
            serde_json::json!({"rooms":ROOMS,"jambs":jambs,"returns":returns,"oblique":oblique,"lateral":lateral,"counts":counts,"area_rugs":rugs,"supported_furniture":supported,"supported_kinds":supported_kinds,"max_rug_area_m2":max_rug_area,"sample_seeds":sample_seeds,"distributions":distribution,"elapsed_s":started.elapsed().as_secs_f64()})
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
