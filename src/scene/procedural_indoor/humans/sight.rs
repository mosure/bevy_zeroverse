//! Shared, room-local line of sight for standing conversations and hand gestures.
//! This is independent of camera placement. All coordinates are world metres.
use super::*;
use crate::scene::procedural_indoor::{envelope::polygon, layout::segment_hits_box};

type Blocker = (Option<usize>, (Vec3, Vec3));

#[derive(Default)]
pub(super) struct Sightlines {
    blockers: Option<Vec<Blocker>>,
}

impl Sightlines {
    pub(super) fn blockers(&mut self, scene: &IndoorManifest) -> &[Blocker] {
        self.blockers.get_or_insert_with(|| {
            scene
                .camera_obstacles()
                .into_iter()
                .chain(scene.objects.iter().map(|o| o.bounds()))
                .map(|b| (None, b))
                .chain(scene.humans.iter().map(|p| (Some(p.id), p.bounds())))
                .collect()
        })
    }

    /// Exclude just the target object's own box. The glass is inside it.
    /// All architecture, peer objects and other people still block the ray.
    pub(super) fn visible_object(
        &mut self,
        scene: &IndoorManifest,
        h: &IndoorHuman,
        object: usize,
        eye: Vec3,
        target: Vec3,
    ) -> bool {
        let all = self.blockers(scene);
        let start = all.len() - scene.objects.len() - scene.humans.len();
        let (before, rest) = all.split_at(start + object);
        debug_assert_eq!(rest[0].1, scene.objects[object].bounds());
        clear(
            scene,
            h,
            h.id,
            eye,
            target,
            before.iter().chain(&rest[1..]).copied(),
        )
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
        clear(
            scene,
            h,
            peer,
            eye,
            world,
            self.blockers(scene).iter().copied(),
        )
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
        clear(
            scene,
            h,
            peer,
            eyes,
            face,
            self.blockers(scene)
                .iter()
                .map(|&(id, (lo, hi))| (id, (lo - gap, hi + gap))),
        )
    }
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
    clear(scene, h, peer, eye, target, objects.chain(people))
}

fn clear(
    scene: &IndoorManifest,
    h: &IndoorHuman,
    peer: usize,
    eye: Vec3,
    world: Vec3,
    blockers: impl IntoIterator<Item = Blocker>,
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
    !blockers.into_iter().any(|(id, (lo, hi))| {
        lo.cmple(max).all()
            && hi.cmpge(min).all()
            && id != Some(h.id)
            && id != Some(peer)
            && segment_hits_box(eye, world, lo, hi)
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
