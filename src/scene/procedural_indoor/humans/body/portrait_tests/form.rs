use super::*;
use crate::scene::procedural_indoor::humans::{form::SurfaceForm, morphology};

#[test]
fn free_fingers_curl_progressively_while_supported_palms_keep_their_fit() {
    use crate::scene::procedural_indoor::humans::{contact::WorktopContact, poses::PoseProgram};
    let mut person = actor(19);
    person.pose = HumanPoseKind::SeatedWorking;
    let mut program = PoseProgram::sample(person.seed, person.pose);
    program.index_extension = [0.; 2];
    program.finger_curl = [0.18; 2];
    let curl = program.digit_flexion(0, 5, 2);
    assert!(curl > program.digit_flexion(0, 2, 2));
    assert!(curl > program.digit_flexion(0, 5, 3));
    person.joints = program.solve(person.stature, person.build, person.shoulder_width, true);
    person.pose_program = Some(program);
    for contact in [false, true] {
        person.worktop_contact = contact.then(|| WorktopContact {
            table: 0,
            height: 0.72,
            outline: vec![
                Vec2::new(-0.60, -0.85),
                Vec2::new(0.60, -0.85),
                Vec2::new(0.60, -0.15),
                Vec2::new(-0.60, -0.15),
            ],
            palms: [true; 2],
        });
        let posed = build_uncached(&person, reference());
        let mut same = person.clone();
        same.pose_program.as_mut().unwrap().finger_cascade = None;
        let control = build_uncached(&same, reference());
        assert_eq!(posed.local_joints, control.local_joints);
        assert_eq!(
            posed.parts.keys().collect::<Vec<_>>(),
            control.parts.keys().collect::<Vec<_>>()
        );
        assert_eq!(
            posed.parts[&HumanSurface::Skin].positions
                == control.parts[&HumanSurface::Skin].positions,
            contact
        );
    }
}

#[test]
fn extreme_surface_forms_preserve_globes_landmarks_and_triangle_orientation() {
    let body = reference();
    let names = body.bone_hierarchy().0;
    let index = |name: &str| names.iter().position(|v| v == name).unwrap();
    let rotate = |p: &[f64]| Vec3::new(-p[0] as f32, p[2] as f32, p[1] as f32);
    let faces = &body.faces_quads().data;
    let dominant = dominant_bones(body);
    let mut changed = [0; 3];
    let mut peak = [0.0_f32; 3];
    let mut tested = 0;
    let mut min_feature = Vec3::splat(f32::INFINITY);
    for seed in [
        3, 67, 101, 742, 7, 29, 56, 139, 218, 331, 562, 711, 808, 883, 972, 1007,
    ] {
        let shape = morphology::phenotype(&actor(seed));
        let params: Vec<_> = body
            .metadata()
            .metadata
            .phenotype_labels
            .iter()
            .map(|name| shape.value(name))
            .collect();
        let base = body
            .forward(AnnyInput {
                phenotype_inputs: Some(&params),
                ..Default::default()
            })
            .unwrap();
        let rest: Vec<_> = base
            .rest_vertices
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| rotate(p))
            .collect();
        let head = |name| {
            let m = &base.rest_bone_poses.data.as_chunks::<16>().0[index(name)];
            rotate(&[m[3], m[7], m[11]])
        };
        let eyes = [head("eye.L"), head("eye.R")];
        let eye = (eyes[0] + eyes[1]) * 0.5;
        let pelvis = (head("upperleg01.L") + head("upperleg01.R")) * 0.5;
        let shoulders = (head("upperarm01.L") + head("upperarm01.R")) * 0.5;
        // Exercise one identity axis at a time, directly on this shaped rest
        // mesh. A sampled parameter only counts if the surface actually moves.
        let mut peak_axis = Vec3::ZERO;
        let mut baseline = SurfaceForm::sample(seed);
        baseline.lower_face = None;
        let mut unmodified = rest.clone();
        baseline.fit(
            &mut unmodified,
            faces,
            eyes,
            pelvis,
            shoulders,
            Default::default(),
        );
        let mouth_width = |v: &[Vec3]| {
            let (lo, hi) = crate::scene::procedural_indoor::humans::anatomy::lip_bounds(v, faces);
            hi.x - lo.x
        };
        for axis in 0..3 {
            let mut form = baseline;
            form.lower_face = Some(crate::scene::procedural_indoor::humans::form::LowerFace {
                nose_half_width_m: if axis == 0 { 0.0045 } else { 0. },
                mouth_half_width_m: if axis == 1 { 0.0065 } else { 0. },
                chin_projection_m: if axis == 2 { 0.010 } else { 0. },
            });
            let mut shaped = rest.clone();
            form.fit(
                &mut shaped,
                faces,
                eyes,
                pelvis,
                shoulders,
                Default::default(),
            );
            if axis == 1 {
                peak_axis[axis] = mouth_width(&shaped) - mouth_width(&unmodified);
            } else {
                peak_axis[axis] = shaped
                    .iter()
                    .zip(&unmodified)
                    .map(|(a, b)| {
                        if axis == 2 {
                            b.z - a.z
                        } else {
                            (a.x - b.x).abs()
                        }
                    })
                    .fold(0., f32::max);
            }
        }
        min_feature = min_feature.min(peak_axis);
        for s in [-1., 1.] {
            let form = SurfaceForm {
                lower_face: Some(crate::scene::procedural_indoor::humans::form::LowerFace {
                    nose_half_width_m: -s * 0.0045,
                    mouth_half_width_m: s * 0.0065,
                    chin_projection_m: s * 0.010,
                }),
                lid_angles: [0.16, 0.055],
                jaw_width: s * 0.010,
                cheek_projection: -s * 0.007,
                nose_projection: s * 0.007,
                mouth_corner_lift: s * 0.005,
                waist_width: -s * 0.022,
                abdomen_projection: s * 0.025,
            };
            assert!(form.valid());
            let mut fitted = rest.clone();
            let expression = crate::scene::procedural_indoor::humans::expression::Expression {
                smile: if s > 0. { 1. } else { -0.35 },
                asymmetry: s * 0.23,
                lip_press: 0.85,
            };
            form.fit(&mut fitted, faces, eyes, pelvis, shoulders, expression);
            let lids_before = fitted.clone();
            // Combine the most closed resting lid with maximum task-gaze follow.
            eyelids::fit(
                body,
                &mut fitted,
                eyes,
                [form.lid_angles[0] + 0.104, form.lid_angles[1]],
            );
            for (i, (&p, &q)) in rest.iter().zip(&fitted).enumerate() {
                let d = q.distance(p);
                if p.y <= pelvis.y || p.y > eye.y + 0.09 {
                    assert_eq!(p, q);
                }
                if d > 0.0001 {
                    let region = if fitted[i] != lids_before[i] {
                        0
                    } else if p.y > shoulders.y {
                        1
                    } else {
                        2
                    };
                    changed[region] += 1;
                    peak[region] = peak[region].max(d);
                }
            }
            for q in faces.as_chunks::<4>().0 {
                let ids = q.map(|i| i as usize);
                if ["eye.L", "eye.R"].contains(&names[dominant[ids[0]]].as_str()) {
                    assert_eq!(
                        ids.map(|i| rest[i]),
                        ids.map(|i| fitted[i]),
                        "iris at {seed}"
                    );
                }
                for [a, b, c] in [[ids[0], ids[1], ids[2]], [ids[0], ids[2], ids[3]]] {
                    if [a, b, c].iter().all(|&i| rest[i] == fitted[i]) {
                        continue;
                    }
                    let old = (rest[b] - rest[a]).cross(rest[c] - rest[a]);
                    if old.length_squared() < 1e-17 {
                        continue;
                    }
                    let new = (fitted[b] - fitted[a]).cross(fitted[c] - fitted[a]);
                    assert!(old.dot(new) > 0., "inverted face in seed {seed}, vertex {a} {b} {c}, point {:?}, original and fitted areas {} {}", rest[a], old.length(), new.length());
                    tested += 1;
                }
            }
        }
    }
    println!("minimum realized alar half-width / lip span / chin projection across 16 adults {min_feature:?} m");
    assert!(
        min_feature.cmpgt(Vec3::new(0.0020, 0.004, 0.005)).all(),
        "{min_feature:?}"
    );
    assert!(changed.iter().all(|&n| n > 500));
    assert!(
        (0.001..0.005).contains(&peak[0])
            && (0.006..0.021).contains(&peak[1])
            && (0.012..0.034).contains(&peak[2]),
        "{peak:?}"
    );
    println!("{tested} deformed triangles at 16 phenotypes and two opposite fit extremes; lid, face, torso changed counts {changed:?}, max displacements {peak:?} m");
}
