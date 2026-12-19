//! Attendance is shared across a gathering. The density control specifies the
//! mean requested fraction across room seeds, with explicit empty and full meetings.
use super::*;
use crate::scene::procedural_indoor::layout::functional::ReservationRole;

pub(in super::super) const VERSION: u32 = 382;

/// Offered positions and initial demand, before checking individual bodies and poses.
/// Admitted people and their supports are recorded individually in the manifest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoomAttendance {
    pub seated_positions: usize,
    pub requested_seated: usize,
    pub standing_positions: usize,
    pub requested_standing: usize,
}

type StandingSite = (Vec3, f32, HumanPoseKind);

#[derive(Default)]
pub(super) struct StandingPlan {
    pub(super) sites: Vec<StandingSite>,
    missed_presenter: bool,
}

impl StandingPlan {
    /// A drawn lectern or board position can fall behind a desk or on a
    /// circulation route. Reuse one offered patch in view of the audience.
    /// The seated cast has settled by now and the demand stays unchanged.
    pub(super) fn recover_presenter(&mut self, scene: &mut IndoorManifest, room: &RoomGeometry) {
        if !self.missed_presenter || !scene.humans.iter().any(|h| h.pose.seated() && !h.neighbor) {
            return;
        }
        let mut rng = stream(scene.seed, u64::from_le_bytes(*b"FloorMic"));
        let mut sightlines = sight::Sightlines::default();
        for (index, &(p, _, _)) in self.sites.iter().take(8).enumerate() {
            let peer = scene
                .humans
                .iter()
                .filter(|h| {
                    let range = h.position.xz().distance_squared(p.xz());
                    h.pose.seated()
                        && !h.neighbor
                        && (1.4 * 1.4..=7. * 7.).contains(&range)
                        && sight::facing(h, p + Vec3::Y * 1.62) > 0.48
                })
                .choose(&mut rng);
            let Some(peer) = peer else { continue };
            let mut actor = sample_person(
                rng.random(),
                scene.objects.len() + scene.humans.len(),
                p,
                0.,
                HumanPoseKind::StandingPresenting,
                None,
                false,
            );
            let target = sight::head(peer);
            conversation::turn(&mut actor, target, rng.random_range(-0.51..0.51), &mut rng);
            let (lo, hi) = actor.bounds();
            if standing_access(scene, lo, hi)
                && placement_clear_with_columns(scene, &actor, &room.columns)
                && sightlines.visible(scene, &actor, peer.id, sight::head(&actor), target)
            {
                scene.humans.push(actor);
                self.sites.remove(index);
                break;
            }
            scene.rejected_human_placements += 1;
        }
    }
}

impl RoomAttendance {
    pub(super) fn sample(
        scene: &IndoorManifest,
        seated_positions: usize,
        density: f32,
        room: &RoomGeometry,
    ) -> (Self, StandingPlan) {
        let mut rng = stream(scene.seed, u64::from_le_bytes(*b"RoomFill"));
        let fraction = fraction(density, &mut rng);
        let plan = standing_positions(
            scene,
            &mut stream(scene.seed, u64::from_le_bytes(*b"RoomFeet")),
            room,
        );
        (
            Self {
                seated_positions,
                requested_seated: count(seated_positions, fraction, &mut rng),
                standing_positions: plan.sites.len(),
                requested_standing: count(plan.sites.len(), fraction, &mut rng),
            },
            plan,
        )
    }
}

fn browsing(layout: IndoorLayout) -> bool {
    layout.is_retail() || matches!(layout, IndoorLayout::Gallery | IndoorLayout::Showroom)
}

pub(super) fn has_browsing_floor(scene: &IndoorManifest) -> bool {
    scene.generator_version >= crate::scene::procedural_indoor::program::LOCAL_ACTIVITY_VERSION
        && (browsing(scene.layout)
            || scene.layout == IndoorLayout::PublicSuite
                && scene
                    .functional_programs()
                    .iter()
                    .any(|p| browsing(p.activity)))
}

pub(super) fn gathering(scene: &IndoorManifest) -> bool {
    let hosts = |layout| {
        matches!(
            layout,
            IndoorLayout::Conference
                | IndoorLayout::OpenOffice
                | IndoorLayout::Coworking
                | IndoorLayout::Library
                | IndoorLayout::Training
                | IndoorLayout::Classroom
                | IndoorLayout::LectureHall
                | IndoorLayout::Cafeteria
                | IndoorLayout::Cafe
                | IndoorLayout::Restaurant
        ) || (scene.generator_version
            >= crate::scene::procedural_indoor::program::LOCAL_ACTIVITY_VERSION
            && browsing(layout))
    };
    scene.generator_version >= VERSION
        && (hosts(scene.layout)
            || scene.layout == IndoorLayout::PublicSuite
                && scene
                    .functional_programs()
                    .iter()
                    .any(|p| hosts(p.activity)))
}

fn fraction(density: f32, rng: &mut ChaCha8Rng) -> f32 {
    if density == 0. || density == 1. {
        return density;
    }
    if rng.random_bool(0.20) {
        return if rng.random_bool(density.into()) {
            1.
        } else {
            0.
        };
    }
    // For U uniform in [0,1), E[U^((1-d)/d)] = d. The same quantile moves
    // continuously toward full attendance as the caller increases density.
    rng.random::<f32>().powf((1. - density) / density)
}

pub(super) fn count(capacity: usize, fraction: f32, rng: &mut ChaCha8Rng) -> usize {
    let n = capacity as f32 * fraction;
    n.floor() as usize + usize::from(rng.random_bool(n.fract().into()))
}

pub(super) fn standing_access(scene: &IndoorManifest, lo: Vec3, hi: Vec3) -> bool {
    scene.functional_programs().iter().all(|p| {
        p.reservations.iter().all(|r| {
            matches!(
                r.role,
                ReservationRole::Queue | ReservationRole::Viewing | ReservationRole::Browsing
            ) || !r.overlaps(lo, hi)
        })
    })
}

/// Let a diner or delegate pull a loose chair back a few centimetres. Only
/// commit the new chair position if both the furniture and the original actor
/// fit. Fixed row seats, occupied floor routes and attached props stay protected.
pub(super) fn pull_back_chair(
    scene: &mut IndoorManifest,
    id: usize,
    engagement: f32,
    computers: &std::collections::BTreeSet<usize>,
    saved: &ChaCha8Rng,
    room: &RoomGeometry,
) -> Option<IndoorHuman> {
    let chair = scene.objects[id].clone();
    let table = scene.objects.get(chair.interaction_target?)?;
    let lounge = scene.generator_version
        >= crate::scene::procedural_indoor::objects::chairs::OCCUPIED_LOUNGE
        && chair.variant == 8;
    let low = lounge && table.kind == ObjectKind::CoffeeTable;
    if chair.neighbor
        || chair.variant == 11
        || !(low || matches!(table.kind, ObjectKind::Table | ObjectKind::Desk))
    {
        return None;
    }
    let away = chair.transform().rotation * Vec3::Z;
    if away.dot(chair.position - table.position) <= 0. {
        return None;
    }
    let mut settings = Vec::new();
    for o in &scene.objects {
        if o.support == Some(id) {
            return None;
        }
        if o.interaction_target == Some(id) {
            if !scene.chair_item_in_reach(o, &chair) {
                return None;
            }
            settings.push(o.id);
        }
    }
    let mut fit_rng = stream(chair.seed, u64::from_le_bytes(*b"SeatBack"));
    let pitch = fit_rng.random_range(0.09..0.125);
    let desk_row = scene.layout == IndoorLayout::LectureHall
        && table.kind == ObjectKind::Desk
        && scene.generator_version
            >= crate::scene::procedural_indoor::program::LOCAL_ACTIVITY_VERSION;
    // A full backward step can put a plate or its linen just out of
    // reach. Try a shorter diagonal slide to clear a leg or an elbow.
    let dining = scene.generator_version >= 499
        && settings
            .iter()
            .any(|&i| scene.objects[i].kind == ObjectKind::Dishware);
    let sideways = (desk_row || dining || lounge).then(|| {
        let right = chair.transform().rotation * Vec3::X;
        let shift = if dining { 0.63 * pitch } else { pitch };
        right
            * if fit_rng.random_bool(0.5) {
                shift
            } else {
                -shift
            }
    });
    // A desk leg or a neighboring elbow can be beside the user's midline.
    // A loose chair can move across its own station without backing into the aisle.
    let offsets = (1..=3).map(|step| away * (pitch * step as f32)).chain(
        sideways
            .into_iter()
            .flat_map(|side| [away * (pitch * 0.5) + side, away * (pitch * 0.5) - side]),
    );
    for offset in offsets {
        let mut moved = chair.clone();
        moved.position += offset;
        if !scene.placement_clear_with_structure(&moved, 0.014, false, &room.columns)
            || settings
                .iter()
                .any(|&i| !scene.chair_item_in_reach(&scene.objects[i], &moved))
        {
            continue;
        }
        let (lo, hi) = moved.bounds();
        if scene.humans.iter().any(|h| {
            let (a, b) = h.bounds();
            a.cmplt(hi).all() && b.cmpgt(lo).all()
        }) {
            continue;
        }
        scene.objects[id] = moved;
        if let Some(h) = chair_occupant(scene, id, engagement, computers, &mut saved.clone(), room)
        {
            return Some(h);
        }
        scene.objects[id] = chair.clone();
    }
    None
}

pub(super) fn attendee_pose(rng: &mut ChaCha8Rng) -> HumanPoseKind {
    match rng.random_range(0..10) {
        0..=3 => HumanPoseKind::StandingConversation,
        4..=6 => HumanPoseKind::StandingRelaxed,
        7..=8 => HumanPoseKind::StandingWalking,
        _ => HumanPoseKind::StandingReading,
    }
}

/// Offer a dispersed set of main-floor locations. Each patch gets a few chances
/// to find free floor. Teaching rooms leave more room between standing attendees
/// than dining spaces. The final fitted pose still goes through full clearance.
fn standing_positions(
    scene: &IndoorManifest,
    rng: &mut ChaCha8Rng,
    room: &RoomGeometry,
) -> StandingPlan {
    let dining = matches!(
        scene.layout,
        IndoorLayout::Cafeteria | IndoorLayout::Cafe | IndoorLayout::Restaurant
    );
    let pitch = if dining || has_browsing_floor(scene) {
        rng.random_range(2.5..3.6)
    } else {
        rng.random_range(3.5..5.0)
    };
    let extent = scene.room_size.xz() - Vec2::splat(1.2);
    let nx = (extent.x / pitch).round().max(1.) as usize;
    let nz = (extent.y / pitch).round().max(1.) as usize;
    let cell = extent / Vec2::new(nx as f32, nz as f32);
    let obstacles: Vec<_> = scene
        .objects
        .iter()
        .filter(|o| !o.neighbor && o.kind != ObjectKind::Rug)
        .map(|o| o.bounds())
        .chain(room.columns.get_or_init(|| scene.columns()).iter().copied())
        .collect();
    // Offer contextual locations (e.g. a presenter by the actual lectern) in
    // their own patch, and use jittered free floor for the rest of the group.
    let presentation = matches!(
        scene.layout,
        IndoorLayout::Conference
            | IndoorLayout::LectureHall
            | IndoorLayout::Training
            | IndoorLayout::Classroom
    ) || scene.functional_programs().iter().any(|p| {
        matches!(
            p.activity,
            IndoorLayout::Classroom | IndoorLayout::LectureHall
        )
    });
    let contextual: Vec<_> = (0..4)
        .map(|i| {
            let pose = if i == 0 && presentation && rng.random_bool(0.72) {
                HumanPoseKind::StandingPresenting
            } else {
                attendee_pose(rng)
            };
            let (p, yaw) = standing_candidate(scene, pose, rng);
            (p, yaw, pose)
        })
        .collect();
    let mut positions = Vec::new();
    for iz in 0..nz {
        for ix in 0..nx {
            let origin = Vec2::new(ix as f32, iz as f32) * cell - 0.5 * extent;
            let mut context = contextual
                .iter()
                .copied()
                .find(|(p, _, _)| p.xz().cmpge(origin).all() && p.xz().cmplt(origin + cell).all());
            for _ in 0..4 {
                let (p, yaw, pose) = context.take().unwrap_or_else(|| {
                    let offset =
                        Vec2::new(rng.random_range(0.06..0.94), rng.random_range(0.06..0.94));
                    let xz = origin + offset * cell;
                    (
                        Vec3::new(xz.x, scene.floor_height(xz), xz.y),
                        rng.random_range(-PI..PI),
                        attendee_pose(rng),
                    )
                });
                let lo = p - Vec3::new(0.25, 0., 0.25);
                let hi = p + Vec3::new(0.25, 1.78, 0.25);
                if obstacles
                    .iter()
                    .any(|&(a, b)| lo.cmplt(b).all() && hi.cmpgt(a).all())
                    || !standing_access(scene, lo, hi)
                    || scene.entry_approach_overlaps(lo, hi)
                    || scene
                        .program
                        .as_ref()
                        .is_some_and(|p| !p.portal_clear(lo, hi))
                    || scene.envelope.as_ref().is_some_and(|e| {
                        !super::super::super::envelope::polygon::box_inside(
                            &e.footprint,
                            lo.xz(),
                            hi.xz(),
                            0.30,
                        )
                    })
                    || scene.minimum_ceiling_height(lo.xz(), hi.xz()) < hi.y + 0.15
                    || !scene.floor_support_clear(lo, hi)
                {
                    continue;
                }
                positions.push((p, yaw, pose));
                break;
            }
        }
    }
    positions.shuffle(rng);
    // An admitted speaker can lead a small class as well as a full one. The
    // location was fitted to this room's lectern, display or free floor above.
    let speaker = positions
        .iter()
        .position(|site| site.2 == HumanPoseKind::StandingPresenting);
    if let Some(speaker) = speaker {
        positions.swap(0, speaker);
    }
    StandingPlan {
        sites: positions,
        missed_presenter: scene.generator_version >= 458
            && speaker.is_none()
            && contextual[0].2 == HumanPoseKind::StandingPresenting,
    }
}

#[cfg(test)]
mod tests;
