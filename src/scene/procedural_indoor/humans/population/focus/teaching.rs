//! A seated listener may attend to an installed writing surface or the
//! person addressing this audience. Sample on the fitted layout. The same
//! decisions apply with a different camera rig or no cameras at all.
use super::*;
use crate::scene::procedural_indoor::{
    layout::{segment_hits_box, IndoorLayout},
    objects::public::furnishing::teaching_board::{writing_faces, WritingFace},
    program::STUDY_PLACES_VERSION,
};
use poses::StudyTarget;

pub(super) struct Lesson {
    program: usize,
    board: usize,
    faces: Vec<WritingFace>,
    attend: f64,
    speaker: f64,
}

impl Lesson {
    pub(super) fn rooms(scene: &IndoorManifest) -> Vec<Self> {
        if scene.generator_version < STUDY_PLACES_VERSION || scene.humans.is_empty() {
            return Vec::new();
        }
        scene
            .assembly_diagnostics
            .programs
            .iter()
            .enumerate()
            .filter_map(|(index, p)| {
                if !matches!(
                    p.activity,
                    IndoorLayout::Classroom | IndoorLayout::LectureHall
                ) {
                    return None;
                }
                let b = p
                    .members
                    .iter()
                    .filter_map(|&id| scene.objects.get(id))
                    .find(|o| o.kind == ObjectKind::TeachingBoard && !o.neighbor)?;
                let faces = writing_faces(b, scene.generator_version);
                if faces.is_empty() {
                    return None;
                }
                // A demonstration, a quiet pause or a class following the board.
                let mut r = stream(b.seed, u64::from_le_bytes(*b"RoomEyes"));
                Some(Self {
                    program: index,
                    board: b.id,
                    faces,
                    attend: r.random_range(0.31..0.87),
                    speaker: r.random_range(0.22..0.81),
                })
            })
            .collect()
    }

    fn presenter(&self, scene: &IndoorManifest, h: &IndoorHuman) -> Option<usize> {
        let zone = &scene.assembly_diagnostics.programs[self.program];
        let eye = sight::head(h);
        scene
            .humans
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                let at = p.position.xz();
                !p.neighbor
                    && p.pose == HumanPoseKind::StandingPresenting
                    && at.cmpge(zone.min).all()
                    && at.cmple(zone.max).all()
                    && at.y < zone.min.y + 0.55 * (zone.max.y - zone.min.y)
                    && sight::facing(p, eye) > 0.26
            })
            .min_by_key(|(_, p)| {
                stream(h.seed, p.seed ^ u64::from_le_bytes(*b"LookTalk")).random::<u64>()
            })
            .map(|(i, _)| i)
    }

    fn choose(
        &self,
        scene: &IndoorManifest,
        h: &IndoorHuman,
        sight: &mut sight::Sightlines,
    ) -> Option<(Look, StudyTarget)> {
        let mut r = stream(h.seed, u64::from_le_bytes(*b"TakePart"));
        if !r.random_bool(self.attend) {
            return None;
        }
        let focus = Focus::new(h)?;
        let local = h.transform().compute_affine().inverse();
        let leaf = r.random_range(0..self.faces.len());
        let next = (leaf + 1) % self.faces.len();
        let targets = if r.random_bool(self.speaker) {
            [None, Some(leaf), Some(next)]
        } else {
            [Some(leaf), Some(next), None]
        };
        for panel in targets {
            let Some(panel) = panel else {
                let Some(i) = self.presenter(scene, h) else {
                    continue;
                };
                let p = &scene.humans[i];
                let rotation = p.transform().rotation * rig::head_rotation(&p.joints, p);
                let target = sight::head(p)
                    + rotation
                        * Vec3::new(
                            r.random_range(-0.032..0.032),
                            r.random_range(-0.049..0.010),
                            -0.070,
                        )
                        * (p.stature / 1.75);
                if let Some(look) = focus.lesson(h, target) {
                    if sight.clear_face(scene, h, p.id, look.eyes, target) {
                        return Some((
                            look,
                            StudyTarget::Presenter(local.transform_point3(target)),
                        ));
                    }
                }
                continue;
            };
            let face = &self.faces[panel];
            let uv = Vec2::new(r.random_range(-0.78..0.78), r.random_range(-0.60..0.80));
            let point = face
                .pose
                .transform_point((uv * face.half_extent).extend(0.));
            // Reject an edge-on leaf and the reverse side. Try a different
            // part of the board if a classmate or pillar obscures this one.
            if (face.pose.rotation * Vec3::Z).dot((focus.eye - point).normalize_or_zero()) < 0.36 {
                continue;
            }
            let Some(look) = focus.lesson(h, point) else {
                continue;
            };
            let right = (point - look.eyes).cross(Vec3::Y).normalize_or_zero();
            if [-0.044, 0.044]
                .into_iter()
                .all(|d| sight.visible_object(scene, h, self.board, look.eyes + d * right, point))
            {
                return Some((look, StudyTarget::Board(local.transform_point3(point))));
            }
        }
        None
    }
}

impl Focus {
    pub(super) fn lesson(&self, h: &IndoorHuman, target: Vec3) -> Option<Look> {
        let look = self.solve(target)?;
        if !(1.1..=23.9).contains(&look.distance_m) {
            return None;
        }
        // Sightlines excludes the wearer's own box. A hand raised to
        // ask a question can still cover the board for this wearer.
        let tf = h.transform();
        let margin = Vec3::splat(0.061 * self.scale);
        for k in [6, 10] {
            let [elbow, wrist, hand] = [k, k + 1, k + 2].map(|i| tf.transform_point(h.joints[i]));
            for (a, b) in [(elbow, wrist), (wrist, hand + (hand - wrist))] {
                if segment_hits_box(look.eyes, target, a.min(b) - margin, a.max(b) + margin) {
                    return None;
                }
            }
        }
        Some(look)
    }
}

pub(super) fn choose(
    lessons: &[Lesson],
    scene: &IndoorManifest,
    h: &IndoorHuman,
    sight: &mut sight::Sightlines,
) -> Option<(Look, StudyTarget)> {
    if h.pose != HumanPoseKind::SeatedListening
        || h.pose_program.as_ref()?.hand_fixation.is_some()
        || h.exercise_support().is_some()
    {
        return None;
    }
    let chair = h.chair?;
    let lesson = lessons.iter().find(|l| {
        scene.assembly_diagnostics.programs[l.program]
            .members
            .contains(&chair)
    })?;
    lesson.choose(scene, h, sight)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lesson_requires_membership_and_a_clear_view() {
        let (mut room, h) = (0..24)
            .find_map(|seed| {
                let room = IndoorManifest::generate_with_humans(
                    seed,
                    IndoorLayout::LectureHall,
                    0.65,
                    0,
                    0.75,
                )
                .unwrap();
                let h = room
                    .humans
                    .iter()
                    .find(|h| {
                        matches!(
                            h.pose_program.as_ref().and_then(|p| p.study_target_m),
                            Some(StudyTarget::Board(_))
                        )
                    })?
                    .clone();
                Some((room, h))
            })
            .unwrap();
        let lessons = Lesson::rooms(&room);
        let choice = |room: &IndoorManifest, h: &IndoorHuman| {
            choose(&lessons, room, h, &mut sight::Sightlines::default())
        };
        let (look, target) = choice(&room, &h).unwrap();
        assert_eq!(
            Some(target),
            h.pose_program.as_ref().unwrap().study_target_m
        );
        assert_eq!(look.yaw, h.head_yaw);
        // Do not let an audience in another part of the building
        // inherit this class's teacher through an opening.
        let class = lessons
            .iter()
            .find(|lesson| {
                room.assembly_diagnostics.programs[lesson.program]
                    .members
                    .contains(&h.chair.unwrap())
            })
            .unwrap()
            .program;
        let program = &mut room.assembly_diagnostics.programs[class];
        let j = program
            .members
            .iter()
            .position(|id| Some(*id) == h.chair)
            .unwrap();
        let chair = program.members.remove(j);
        assert!(choice(&room, &h).is_none());
        room.assembly_diagnostics.programs[class]
            .members
            .insert(j, chair);
        let face = h.transform().transform_point(target.point());
        // Cover the line of sight close to the observer, including
        // both board candidates and the speaker.
        let mut screen = room.objects[lessons[0].board].clone();
        screen.size = Vec3::splat(1.);
        screen.id = room.objects.len();
        screen.position = look.eyes + (face - look.eyes).normalize() * 0.28 - Vec3::Y * 0.5;
        room.objects.push(screen);
        assert!(choice(&room, &h).is_none());
        room.objects.pop();
        assert_eq!(Some((look, target)), choice(&room, &h));
        room.generator_version = STUDY_PLACES_VERSION - 1;
        assert!(Lesson::rooms(&room).is_empty());
    }
}
