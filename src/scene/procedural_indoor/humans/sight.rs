//! Room-local sightlines for conversation, hand gestures and seated attention.
//! This is independent of camera placement. All coordinates are world metres.
use super::*;
use crate::scene::procedural_indoor::{
    envelope::polygon, layout::segment_hits_box, objects::chairs, program::STUDY_PLACES_VERSION,
};

type Blocker = (Option<usize>, (Vec3, Vec3));

#[derive(Default)]
pub(super) struct Sightlines {
    blockers: Option<Vec<Blocker>>,
    // A few tall chairs usually account for many broad-phase hits, from
    // both eyes and on subsequent attempts. Construct their local solids
    // only on demand. Object poses are fixed for the life of this query.
    seats: SeatCache,
}

type SeatCache = std::collections::BTreeMap<usize, Seat>;

struct Seat {
    from_world: Quat,
    parts: Vec<(Vec3, Vec3)>,
}

impl Seat {
    fn blocks(&self, a: Vec3, b: Vec3, gap: Vec3) -> bool {
        // Rotate the two rays or the padded bundle into chair axes.
        // The bundle's half-width is the sum of its projected half-widths.
        let margin = if gap == Vec3::ZERO {
            gap
        } else {
            Mat3::from_quat(self.from_world).abs() * gap
        };
        let (a, b) = (self.from_world * a, self.from_world * b);
        self.parts
            .iter()
            .any(|&(lo, hi)| segment_hits_box(a, b, lo - margin, hi + margin))
    }
}

impl Sightlines {
    pub(super) fn blockers(&mut self, scene: &IndoorManifest) -> &[Blocker] {
        self.snapshot(scene).0
    }

    fn snapshot(&mut self, scene: &IndoorManifest) -> (&[Blocker], &mut SeatCache) {
        let all = self.blockers.get_or_insert_with(|| {
            scene
                .camera_obstacles()
                .into_iter()
                .chain(scene.objects.iter().map(|o| o.bounds()))
                .map(|b| (None, b))
                .chain(scene.humans.iter().map(|p| (Some(p.id), p.bounds())))
                .collect()
        });
        (all, &mut self.seats)
    }

    /// Exclude just the target object's own box. Its face can be recessed.
    /// All architecture, peer objects and other people still block the ray.
    pub(super) fn visible_object(
        &mut self,
        scene: &IndoorManifest,
        h: &IndoorHuman,
        object: usize,
        eye: Vec3,
        target: Vec3,
    ) -> bool {
        self.test(scene, h, eye, target, Subject::Object(object), Vec3::ZERO)
    }

    /// During fitting people may turn in place. Their IDs and order stay fixed.
    pub(super) fn refresh(&mut self, scene: &IndoorManifest, index: usize) {
        if let Some(boxes) = &mut self.blockers {
            let i = boxes.len() - scene.humans.len() + index;
            debug_assert_eq!(boxes[i].0, Some(scene.humans[index].id));
            boxes[i].1 = scene.humans[index].bounds();
        }
    }

    pub(super) fn visible(
        &mut self,
        scene: &IndoorManifest,
        h: &IndoorHuman,
        peer: usize,
        eye: Vec3,
        world: Vec3,
    ) -> bool {
        self.test(scene, h, eye, world, Subject::Person(peer), Vec3::ZERO)
    }

    /// A clear centre ray can graze a partition or monitor and leave one
    /// pupil unable to see the face. Test the bundle once, keeping room for
    /// both orbits at the origin and the chosen facial landmark at the far end.
    pub(super) fn clear_face(
        &mut self,
        scene: &IndoorManifest,
        h: &IndoorHuman,
        peer: usize,
        eyes: Vec3,
        face: Vec3,
    ) -> bool {
        let gap = Vec3::new(0.080, 0.060, 0.080);
        self.test(scene, h, eyes, face, Subject::Person(peer), gap)
    }

    fn test(
        &mut self,
        scene: &IndoorManifest,
        h: &IndoorHuman,
        eye: Vec3,
        world: Vec3,
        subject: Subject,
        gap: Vec3,
    ) -> bool {
        let (all, seats) = self.snapshot(scene);
        let first = all.len() - scene.objects.len() - scene.humans.len();
        let (peer, skip) = match subject {
            Subject::Object(id) => {
                debug_assert_eq!(all[first + id].1, scene.objects[id].bounds());
                (h.id, Some(first + id))
            }
            Subject::Person(id) => (id, None),
        };
        let fitted = h.pose.seated() && scene.generator_version >= STUDY_PLACES_VERSION;
        clear(
            scene,
            h,
            peer,
            eye,
            world,
            all.iter().map(|&(id, (lo, hi))| (id, (lo - gap, hi + gap))),
            |index| {
                if Some(index) == skip {
                    return false;
                }
                if !fitted || index < first || index >= first + scene.objects.len() {
                    return true;
                }
                let o = &scene.objects[index - first];
                if o.kind != ObjectKind::Chair {
                    return true;
                }
                // A chair's outer box includes the empty space between
                // the armrests, directly in front of the reader's eyes.
                // Keep the actual back, pan, arms and tablet in the way.
                let seat = seats.entry(o.id).or_insert_with(|| Seat {
                    from_world: Quat::from_rotation_y(-o.yaw),
                    parts: chairs::clearance_boxes_at(o, scene.generator_version),
                });
                seat.blocks(eye - o.position, world - o.position, gap)
            },
        )
    }
}

enum Subject {
    Object(usize),
    Person(usize),
}

/// Early chair placement can still move furniture, and not all the people
/// have been placed. Query current heights and bounds after the structural
/// check without taking a stale snapshot of the partially populated room.
pub(super) fn clear_during_placement(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    peer: usize,
    eye: Vec3,
    target: Vec3,
) -> bool {
    let low = eye.y.min(target.y);
    let high = eye.y.max(target.y);
    let objects = scene
        .objects
        .iter()
        .filter(|o| o.position.y <= high && o.position.y + o.size.y >= low)
        .map(|o| (None, o.bounds()));
    let people = scene.humans.iter().map(|p| (Some(p.id), p.bounds()));
    clear(scene, h, peer, eye, target, objects.chain(people), |_| true)
}

fn clear(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    peer: usize,
    eye: Vec3,
    world: Vec3,
    blockers: impl IntoIterator<Item = Blocker>,
    mut obstructs: impl FnMut(usize) -> bool,
) -> bool {
    if !h.neighbor
        && scene
            .envelope
            .as_ref()
            .is_some_and(|e| !polygon::segment_inside(&e.footprint, eye.xz(), world.xz(), 0.))
    {
        return false;
    }
    let min = eye.min(world);
    let max = eye.max(world);
    !blockers
        .into_iter()
        .enumerate()
        .any(|(index, (id, (lo, hi)))| {
            lo.cmple(max).all()
                && hi.cmpge(min).all()
                && id != Some(h.id)
                && id != Some(peer)
                && segment_hits_box(eye, world, lo, hi)
                && obstructs(index)
        })
}

pub(super) fn head(h: &IndoorHuman) -> Vec3 {
    h.transform().transform_point(h.joints[4])
}

/// Use the actual inclined head instead of the heading at the feet.
pub(super) fn facing(h: &IndoorHuman, target: Vec3) -> f32 {
    let forward = h.transform().rotation * rig::head_rotation(&h.joints, h) * Vec3::NEG_Z;
    forward.dot((target - head(h)).normalize_or_zero())
}

/// Independent check in local pose space. Skip the tissue at the
/// sockets and the wearer's glasses, but count sleeves, hands and hair.
#[cfg(test)]
pub(super) fn self_occlusion(
    body: &HumanAssembly,
    eyes: [Vec3; 2],
    target: Vec3,
) -> Option<HumanSurface> {
    use crate::scene::procedural_indoor::envelope::ray_triangle;
    for eye in eyes {
        let ray = target - eye;
        let minimum = 0.069 / ray.length();
        for (surface, part) in &body.parts {
            let crossed = part.indices.as_chunks::<3>().0.iter().any(|face| {
                let p = face.map(|i| Vec3::from(part.positions[i as usize]));
                ray_triangle(eye, ray, p).is_some_and(|t| t < 1. && t > minimum)
            });
            if crossed {
                return Some(*surface);
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::layout::IndoorLayout;

    #[test]
    fn a_reader_can_see_over_the_pan_but_not_through_the_chair_back() {
        let mut room =
            IndoorManifest::generate_with_humans(1, IndoorLayout::Classroom, 0.65, 0, 0.75)
                .unwrap();
        let reader = room.wearer(17_827_296_952_429_671_698).clone();
        let page = room
            .objects
            .iter()
            .find(|o| o.kind == ObjectKind::Notepad && o.interaction_target == reader.chair)
            .unwrap()
            .id;
        let target = reader.transform().transform_point(
            reader
                .pose_program
                .as_ref()
                .unwrap()
                .page_target_m()
                .unwrap(),
        );
        let chair = &room.objects[reader.chair.unwrap()];
        let tf = chair.transform();
        let eye = tf.transform_point(Vec3::new(0., 1.20, 0.02));
        let (lo, hi) = chair.bounds();
        assert!(segment_hits_box(eye, target, lo, hi));
        let mut lines = Sightlines::default();
        assert!(lines.visible_object(&room, &reader, page, eye, target));
        assert!(lines.seats.contains_key(&chair.id));
        let warmed = lines.seats.len();
        let mid = tf.transform_point(Vec3::new(0., 0.86, -0.10));
        let behind = tf.transform_point(Vec3::new(0., 0.86, 0.52));
        assert!(!lines.visible_object(&room, &reader, page, mid, behind));
        assert!(!lines.clear_face(&room, &reader, reader.id, mid, behind));
        assert!(lines.visible_object(&room, &reader, page, eye, target));
        assert_eq!(lines.seats.len(), warmed);
        // Replay of a stored room keeps its original sightline policy.
        room.generator_version = STUDY_PLACES_VERSION - 1;
        assert!(!Sightlines::default().visible_object(&room, &reader, page, eye, target));
    }
}
