use super::*;
use crate::scene::procedural_indoor::{
    envelope::ray_triangle,
    layout::{segment_hits_box, IndoorLayout, IndoorObject},
    materials::{finish_slot, paper, variants, Surface},
    objects::{self, ObjectKind},
};

// Recover the printed face in the same coordinates as the eyes. A tablet or
// page-sized bounding box would accept side hits, backings and blank covers.
struct Page {
    slot: usize,
    triangles: Vec<([Vec3; 3], [Vec2; 3])>,
    down: Vec3,
}
impl Page {
    fn from_mesh(room: &IndoorManifest, h: &IndoorHuman, item: &IndoorObject) -> Option<Self> {
        let inverse = h.transform().to_matrix().inverse();
        let local = inverse * item.transform().to_matrix();
        let mesh = objects::build_manifest_object(room, item);
        let (label, g) = mesh.parts.iter().find_map(|((surface, label), g)| {
            (*surface == Surface::PrintedPaper).then_some((label, g))
        })?;
        let vertices: Vec<_> = g
            .positions
            .iter()
            .map(|p| local.transform_point3((*p).into()))
            .collect();
        let triangles = g
            .indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|f| {
                (
                    f.map(|i| vertices[i as usize]),
                    f.map(|i| Vec2::from(g.uvs[i as usize])),
                )
            })
            .collect();
        let mut down = Vec3::ZERO;
        for &[i, j, k] in g.indices.as_chunks::<3>().0 {
            let [a, b, c] = [i, j, k].map(|e| e as usize);
            let du = Vec2::from(g.uvs[b]) - Vec2::from(g.uvs[a]);
            let dv = Vec2::from(g.uvs[c]) - Vec2::from(g.uvs[a]);
            down += ((vertices[c] - vertices[a]) * du.x - (vertices[b] - vertices[a]) * dv.x)
                * du.perp_dot(dv).signum();
        }
        let down = down.normalize();
        let slot = finish_slot(Surface::PrintedPaper, label).unwrap();
        Some(Self {
            triangles,
            down,
            slot,
        })
    }

    fn uv(&self, eye: Vec3, at: Vec3) -> Option<Vec2> {
        let ray = at - eye;
        self.triangles.iter().find_map(|&(p, uv)| {
            let t = ray_triangle(eye, ray, p)?;
            let u = p[1] - p[0];
            let v = p[2] - p[0];
            let delta = eye + ray * t - p[0];
            let normal = u.cross(v);
            let a = delta.cross(v).dot(normal) / normal.length_squared();
            let b = u.cross(delta).dot(normal) / normal.length_squared();
            Some(uv[0] * (1. - a - b) + uv[1] * a + uv[2] * b)
        })
    }

    // Use the emitted mesh's finish index and the actual baked base mip.
    // A book's leaf is narrower than a full page and curved near the seam.
    fn check_print(&self, room: &IndoorManifest, eyes: [Vec3; 2], at: Vec3, n: &mut Pages) {
        let seed = variants::content_seed(room.material_seed(), Surface::PrintedPaper, self.slot);
        let pixels = paper::prepare_slot(seed, self.slot).data.unwrap();
        let ink = |x: usize, y: usize| {
            let i = (x + y * 256) * 4;
            pixels[i..i + 3].iter().any(|&v| v < 108)
        };
        let marks = [0, 128].map(|x| (x..x + 128).any(|u| (0..256).any(|v| ink(u, v))));
        if !marks.contains(&true) {
            return;
        }
        n.written += 1;
        let mut near = true;
        for eye in eyes {
            let uv = self.uv(eye, at).unwrap();
            let [x, y] = uv.to_array().map(|f| (f * 256.) as usize);
            assert!((10..246).contains(&x) && (10..246).contains(&y));
            assert!(
                self.slot < variants::COUNT || marks[usize::from(x >= 128)],
                "room {} landed on the unused leaf at {uv:?}",
                room.seed
            );
            near &= (x - 10..=x + 10).any(|u| (y - 10..=y + 10).any(|v| ink(u, v)));
        }
        n.near_ink += usize::from(near);
    }

    fn hit(&self, eyes: [Vec3; 2], direction: Vec3) -> bool {
        let at = (eyes[0] + eyes[1]) * 0.5 + direction;
        eyes.iter().all(|eye| {
            self.triangles
                .iter()
                .any(|(t, _)| ray_triangle(*eye, (at - *eye).normalize(), *t).is_some())
        })
    }
}

#[derive(Default, Debug)]
struct Pages {
    occupied: usize,
    readable: usize,
    aligned: usize,
    selected: usize,
    hit: usize,
    without_selection: usize,
    folded_upright: usize,
    written: usize,
    near_ink: usize,
}

// Check the *rendered* seat independently of the compact boxes used for
// placement. Chairs close to the ray can have high arms or folding tablets.
fn check_seats(room: &IndoorManifest, eye: Vec3, target: Vec3) -> bool {
    let mut overlaps = false;
    for seat in room.objects.iter().filter(|o| o.kind == ObjectKind::Chair) {
        let (lo, hi) = seat.bounds();
        if !segment_hits_box(eye, target, lo, hi) {
            continue;
        }
        overlaps = true;
        let local = seat.transform().compute_affine().inverse();
        let origin = local.transform_point3(eye);
        let d = local.transform_point3(target) - origin;
        let mesh = objects::build_manifest_object(room, seat);
        for part in mesh.parts.values() {
            for face in part.indices.as_chunks::<3>().0 {
                let p = face.map(|i| Vec3::from(part.positions[i as usize]));
                assert!(
                    !ray_triangle(origin, d, p).is_some_and(|t| t < 1.),
                    "sightline through chair {} in room {}",
                    seat.id,
                    room.seed
                );
            }
        }
    }
    overlaps
}

fn page_checks(layout: IndoorLayout, seeds: impl Iterator<Item = u64>) {
    let mut counts = [Pages::default(), Pages::default()];
    let mut above_seat = 0;
    for seed in seeds {
        let room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.75).unwrap();
        for item in &room.objects {
            let Some(seat) = item.interaction_target else {
                continue;
            };
            if !matches!(item.kind, ObjectKind::Notebook | ObjectKind::Notepad) {
                continue;
            }
            let Some(person) = room.humans.iter().find(|p| p.chair == Some(seat)) else {
                continue;
            };
            let pose = person.pose_program.as_ref().unwrap();
            let notebook = item.kind == ObjectKind::Notebook;
            let n = &mut counts[usize::from(notebook)];
            n.occupied += 1;
            if notebook && !objects::literature::parameters(item).opened {
                // A closed cover may also have artwork on the printed chart.
                assert!(pose.page_target_m().is_none());
                continue;
            }
            let page = Page::from_mesh(&room, person, item).unwrap();
            n.readable += 1;
            n.aligned += usize::from(page.down.z > 0.72);
            if notebook {
                let mut folded = item.clone();
                folded.size.x *= 0.5;
                let one = Page::from_mesh(&room, person, &folded).unwrap();
                n.folded_upright += usize::from(one.down.z > 0.72);
            }
            let body = body::build_expressive(person);
            let rig = body.facial_rig.as_ref().unwrap();
            let axis = rig.head * rig.optics.unwrap().1;
            let hit = page.hit(rig.eyes, axis);
            if let Some(goal) = pose.page_target_m() {
                assert!(pose.hand_fixation.is_none() && pose.seated_focus_m.is_none());
                assert!((-0.48..0.22).contains(&pose.head_pitch));
                let at = (rig.eyes[0] + rig.eyes[1]) * 0.5 + axis;
                assert!(
                    at.distance(goal) < 0.0001,
                    "room {seed} actor {} missed by {} m",
                    person.id,
                    at.distance(goal)
                );
                // Trace both sightlines beyond the sockets and glasses through
                // the fitted reader. Even an accurate fixation can point
                // through a raised hand, long fringe or jacket sleeve.
                let mut crossed_envelope = false;
                let tf = person.transform();
                for eye in rig.eyes {
                    crossed_envelope |=
                        check_seats(&room, tf.transform_point(eye), tf.transform_point(at));
                }
                if let Some(surface) =
                    crate::scene::procedural_indoor::humans::sight::self_occlusion(
                        &body, rig.eyes, at,
                    )
                {
                    panic!(
                        "room {seed} actor {} looking through {surface:?}",
                        person.id
                    );
                }
                above_seat += usize::from(crossed_envelope);
                page.check_print(&room, rig.eyes, at, n);
                n.selected += 1;
                n.hit += usize::from(hit);
            } else {
                n.without_selection += usize::from(hit);
            }
        }
    }
    println!("{layout:?} reading pads and open notebooks {counts:?}");
    println!("Sightlines through empty chair space for {above_seat} readers");
    assert!(above_seat > 0);
    let [pads, books] = &counts;
    assert!(books.occupied > books.readable && books.readable > books.folded_upright);
    assert!(pads.readable > 0 && books.readable > 0);
    assert!(pads.selected + books.selected > 0);
    let written = pads.written + books.written;
    let near = pads.near_ink + books.near_ink;
    assert!(
        written > 0 && near * 4 >= written * 3,
        "{near} of {written} near ink"
    );
    for n in counts {
        assert!(n.aligned * 10 >= n.readable * 9);
        assert!(n.hit == n.selected && n.selected < n.readable, "{n:?}");
    }
}

#[test]
#[ignore = "two-eye ray check of shared student desk paper"]
fn inspect_study_pages() {
    page_checks(IndoorLayout::LectureHall, 0..192);
}

fn page_glances(layout: IndoorLayout, rooms: u64) {
    let config = crate::human_motion::HumanMotionConfig {
        engine: crate::human_motion::HumanMotionEngine::Procedural,
        max_actors: 32,
        fraction: 1.,
        locomotion_fraction: 0.,
        frames: 160,
        ..default()
    };
    let mut readers = 0;
    let mut hits = [0; 2];
    let mut samples = 0;
    let mut close = 0;
    for seed in 0..rooms {
        let mut room = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.75).unwrap();
        if !room.humans.iter().any(|h| {
            h.pose_program
                .as_ref()
                .is_some_and(|p| p.page_target_m().is_some())
        }) {
            continue;
        }
        fast::select(&mut room, &config);
        for a in &room.supported_activities {
            let h = room.humans.iter().find(|h| h.id == a.actor_id).unwrap();
            let Some(goal) = h.pose_program.as_ref().and_then(|p| p.page_target_m()) else {
                continue;
            };
            let Some(clock) = a.facial_motion else {
                continue;
            };
            let item = room
                .objects
                .iter()
                .find(|item| {
                    item.interaction_target == h.chair
                        && matches!(item.kind, ObjectKind::Notebook | ObjectKind::Notepad)
                })
                .unwrap();
            let page = Page::from_mesh(&room, h, item).unwrap();
            let mut body = body::build_for_scene(&room, h);
            let eyes = body.facial_rig.as_ref().unwrap().eyes;
            let actor = Participant::new(a.clone(), &mut body, h).unwrap();
            let gaze = actor.gaze.as_deref().unwrap();
            let work = gaze.work.as_ref().unwrap();
            assert!(matches!(work.kind, facial::WorkFocus::Page));
            assert!(
                work.point.distance(goal) < 0.0001,
                "{seed} {} {:?}",
                h.id,
                work.point - goal
            );
            let mut free = Gaze::fit(&body, clock, actor.face_timeline.as_deref(), false).unwrap();
            free.work = None;
            let mut frame = actor.clip.0[0].clone();
            let mut first = None;
            readers += 1;
            for i in (0..=64).chain([0]) {
                let t = i as f32 / 64.;
                actor.clip.sample_into(a.phase(t) / TAU, &mut frame);
                let origins = eyes.map(|p| frame.bones[4].transform_point3(p));
                let from = (origins[0] + origins[1]) * 0.5;
                let angle = (angles(frame.head.inverse() * (work.point - from)) - gaze.rest_angles)
                    .length();
                let aims = [&free, gaze].map(|g| g.target(&actor.clip, t, &frame, Some(a)));
                if i == 0 {
                    if let Some(v) = first {
                        assert_eq!(v, aims);
                        continue;
                    }
                    first = Some(aims);
                }
                if angle < 0.16 {
                    close += 1;
                }
                if angle >= 0.29 {
                    assert!(aims[0].distance(aims[1]) < 1e-5);
                }
                for (j, aim) in aims.into_iter().enumerate() {
                    hits[j] += usize::from(page.hit(origins, frame.head * aim));
                }
                samples += 1;
            }
        }
    }
    println!("Moving readers {readers} actors, {close} small turns, {hits:?} pairs of rays at the paper in {samples} poses");
    assert!(samples > 0 && readers > 0 && hits[1] > hits[0]);
}

#[test]
#[ignore = "paper intersections with moving heads at 65 instants per student"]
fn motion_study_pages() {
    page_glances(IndoorLayout::LectureHall, 128)
}

#[test]
fn reader_aims_at_emitted_print_and_recovers_after_a_seek() {
    // Include layouts where a raised hand used to block the selected page.
    page_checks(IndoorLayout::LectureHall, (0..30).chain([121, 152]));
    page_glances(IndoorLayout::LectureHall, 30);
}

#[test]
#[ignore = "larger two-eye visibility and printed chart test for shared rows"]
fn lecture_page_clearance_survey() {
    page_checks(IndoorLayout::LectureHall, 0..512);
}

#[test]
#[ignore = "stationary and moving gaze over angled classroom tables"]
fn inspect_group_readers() {
    page_checks(IndoorLayout::Classroom, 0..192);
    page_glances(IndoorLayout::Classroom, 512);
}
