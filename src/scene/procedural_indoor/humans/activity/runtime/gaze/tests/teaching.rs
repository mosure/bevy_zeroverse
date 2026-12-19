use super::*;
use crate::scene::procedural_indoor::{
    envelope::ray_triangle,
    humans::{poses::StudyTarget, sight},
    layout::{IndoorLayout, IndoorObject},
    materials::Surface,
    objects::{self, ObjectKind},
};

/// Trace through the two fitted eyes to the installed writing faces. A ray
/// through the frame, behind the board or through a classmate doesn't count.
struct Board {
    id: usize,
    triangles: Vec<[Vec3; 3]>,
}
impl Board {
    fn installed(room: &IndoorManifest, board: &IndoorObject) -> Self {
        let assembly = objects::build_manifest_object(room, board);
        let transform = board.transform();
        let mut triangles = Vec::new();
        for ((surface, _), part) in &assembly.parts {
            if *surface != Surface::Whiteboard {
                continue;
            }
            for ids in part.indices.as_chunks::<3>().0 {
                triangles.push(
                    ids.map(|i| transform.transform_point(part.positions[i as usize].into())),
                );
            }
        }
        assert!(!triangles.is_empty());
        Self {
            id: board.id,
            triangles,
        }
    }

    fn seen(
        &self,
        room: &IndoorManifest,
        h: &IndoorHuman,
        sight: &mut sight::Sightlines,
        eyes: [Vec3; 2],
        focus: Vec3,
    ) -> bool {
        eyes.into_iter().all(|eye| {
            let d = (focus - eye).normalize();
            self.triangles.iter().any(|&tri| {
                let [a, b, c] = tri;
                if d.dot((b - a).cross(c - a)) >= 0. {
                    return false;
                }
                ray_triangle(eye, d, tri)
                    .is_some_and(|t| sight.visible_object(room, h, self.id, eye, eye + t * d))
            })
        })
    }
}

fn survey(count: u64) {
    let mut choices = [0usize; 2];
    let mut missed = vec![];
    for layout in [IndoorLayout::LectureHall, IndoorLayout::Classroom] {
        let mut listeners = 0;
        let mut seen = 0;
        let mut teachers = 0;
        let mut observed = 0;
        let mut rooms = 0;
        for seed in (0..count).chain([69, 86, 102]) {
            let room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.75).unwrap();
            let mut sight = sight::Sightlines::default();
            for area in room
                .assembly_diagnostics
                .programs
                .iter()
                .filter(|p| p.activity == layout)
            {
                let Some(board) = area
                    .members
                    .iter()
                    .map(|&id| &room.objects[id])
                    .find(|b| b.kind == ObjectKind::TeachingBoard)
                else {
                    continue;
                };
                let board = Board::installed(&room, board);
                let presenters: Vec<_> = room
                    .humans
                    .iter()
                    .filter(|p| {
                        !p.neighbor
                            && p.pose == HumanPoseKind::StandingPresenting
                            && p.position.xz().cmpge(area.min).all()
                            && p.position.xz().cmple(area.max).all()
                    })
                    .collect();
                teachers += presenters.len();
                let mut audience = 0;
                let mut aimed = 0;
                for h in &room.humans {
                    if h.neighbor
                        || h.pose != HumanPoseKind::SeatedListening
                        || h.chair.is_none_or(|id| !area.members.contains(&id))
                    {
                        continue;
                    }
                    let actor = body::build_expressive(h);
                    let rig = actor.facial_rig.as_ref().unwrap();
                    let world = h.transform();
                    let eyes = rig.eyes.map(|v| world.transform_point(v));
                    let middle = eyes[0].midpoint(eyes[1]);
                    let focus = middle + world.rotation * (rig.head * rig.optics.unwrap().1);
                    let hit = board.seen(&room, h, &mut sight, eyes, focus);
                    let faces = presenters.iter().any(|p| {
                        let target = sight::head(p);
                        eyes.iter().all(|&eye| {
                            let line = (focus - eye).normalize();
                            let dir = target - eye;
                            let d = dir.dot(line);
                            d > 0.
                                && (dir - d * line).length() < 0.13
                                && sight.visible(&room, h, p.id, eye, target)
                        })
                    });
                    audience += 1;
                    aimed += usize::from(hit);
                    observed += usize::from(faces);
                    if let Some(look) = h.pose_program.as_ref().and_then(|p| p.study_target_m) {
                        let exact = focus.distance(world.transform_point(look.point())) < 0.0001;
                        let (i, on_subject) = match look {
                            StudyTarget::Board(_) => (0, hit),
                            StudyTarget::Presenter(_) => (1, faces),
                            StudyTarget::Page(_) => continue,
                        };
                        choices[i] += 1;
                        if !exact || !on_subject {
                            missed.push((layout, seed, h.id, i, exact, on_subject));
                        }
                    }
                }
                if audience > 0 {
                    rooms += 1;
                    eprintln!("CLASS_TARGETS {layout:?} {seed} {audience} {aimed}");
                }
                listeners += audience;
                seen += aimed;
            }
        }
        eprintln!("INSTRUCTION {layout:?} {rooms} {listeners} {seen} {teachers} {observed}");
        assert!(listeners > 0 && seen > 0 && seen + observed < listeners);
    }
    eprintln!("LESSON_SELECTED {choices:?} missed={missed:?}");
    assert!(missed.is_empty());
    assert!(choices.into_iter().all(|v| v > 0));
}

#[test]
#[ignore = "line of sight to actual writing faces in occupied rooms"]
fn teaching_surface_survey() {
    survey(48);
}

#[test]
fn classroom_attentive_eyes_land_on_visible_teaching_surfaces_and_faces() {
    survey(7);
}

#[test]
fn a_listener_can_glance_across_the_installed_board_and_return() {
    let config = crate::human_motion::HumanMotionConfig {
        engine: crate::human_motion::HumanMotionEngine::Procedural,
        max_actors: 32,
        fraction: 1.,
        locomotion_fraction: 0.,
        frames: 160,
        ..default()
    };
    let mut listeners = 0;
    let mut hits = [0; 2];
    let mut sample_count = 0;
    for seed in [2, 7, 11, 86] {
        let mut room =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::LectureHall, 0.65, 0, 0.75)
                .unwrap();
        let mut sight = sight::Sightlines::default();
        fast::select(&mut room, &config);
        for a in &room.supported_activities {
            let h = room.humans.iter().find(|h| h.id == a.actor_id).unwrap();
            let Some(StudyTarget::Board(goal)) =
                h.pose_program.as_ref().and_then(|p| p.study_target_m)
            else {
                continue;
            };
            let Some(clock) = a.facial_motion else {
                continue;
            };
            let area = room
                .assembly_diagnostics
                .programs
                .iter()
                .find(|p| {
                    p.activity == IndoorLayout::LectureHall && p.members.contains(&h.chair.unwrap())
                })
                .unwrap();
            let board = area
                .members
                .iter()
                .map(|&k| &room.objects[k])
                .find(|o| o.kind == ObjectKind::TeachingBoard)
                .unwrap();
            let board = Board::installed(&room, board);
            let mut b = body::build_for_scene(&room, h);
            let eyes = b.facial_rig.as_ref().unwrap().eyes;
            let actor = Participant::new(a.clone(), &mut b, h).unwrap();
            let gaze = actor.gaze.as_deref().unwrap();
            let work = gaze.work.as_ref().unwrap();
            assert!(matches!(work.kind, facial::WorkFocus::Display));
            assert!(work.point.distance(goal) < 0.0001);
            let mut free = Gaze::fit(&b, clock, actor.face_timeline.as_deref(), false).unwrap();
            free.work = None;
            let mut frame = actor.clip.0[0].clone();
            let mut first = None;
            let mut glance = 0_f32;
            let transform = h.transform();
            for i in (0..=64).chain([0]) {
                let progress = i as f32 / 64.;
                actor.clip.sample_into(a.phase(progress) / TAU, &mut frame);
                let from =
                    eyes.map(|eye| transform.transform_point(frame.bones[4].transform_point3(eye)));
                let middle = from[0].midpoint(from[1]);
                let aims = [&free, gaze].map(|g| g.target(&actor.clip, progress, &frame, Some(a)));
                if i == 0 {
                    if let Some(v) = first {
                        assert_eq!(v, (from, aims));
                        continue;
                    }
                    first = Some((from, aims));
                }
                glance = glance.max(aims[1].angle_between(first.unwrap().1[1]));
                for (k, aim) in aims.into_iter().enumerate() {
                    let focus = middle + transform.rotation * (frame.head * aim);
                    hits[k] += usize::from(board.seen(&room, h, &mut sight, from, focus));
                }
                sample_count += 1;
            }
            assert!(glance > 0.002);
            listeners += 1;
        }
    }
    eprintln!("LESSON_MOTION listeners={listeners} instants={sample_count} hits={hits:?}");
    assert!(listeners >= 4 && hits[1] > hits[0] && hits[1] * 2 > sample_count);
}
