use super::*;
use crate::scene::procedural_indoor::humans::{anatomy, form::HeadProfile, morphology};

#[test]
fn dressed_people_keep_their_poses_and_skin_bindings_through_profile_fitting() {
    use crate::scene::procedural_indoor::layout::{IndoorLayout, IndoorManifest};
    let scene =
        IndoorManifest::generate_with_humans(543, IndoorLayout::Coworking, 0.52, 0, 1.).unwrap();
    assert!(scene.humans.len() >= 4);
    for person in scene.humans.iter().take(4) {
        let mut legacy = person.clone();
        legacy
            .appearance
            .as_mut()
            .unwrap()
            .form
            .as_mut()
            .unwrap()
            .profile = None;
        let a = build_impl(&legacy, reference(), true, Some(ActivityRig::Body)).0;
        let b = build_impl(person, reference(), true, Some(ActivityRig::Body)).0;
        assert_eq!(a.local_joints, b.local_joints);
        assert_eq!(a.local_head_rotation, b.local_head_rotation);
        for s in [
            HumanSurface::Eye,
            HumanSurface::Lip,
            HumanSurface::Top,
            HumanSurface::Trousers,
            HumanSurface::Shoes,
        ] {
            assert_eq!(
                a.parts.get(&s).map(|g| &g.positions),
                b.parts.get(&s).map(|g| &g.positions),
                "{s:?}"
            );
        }
        let skin = &b.parts[&HumanSurface::Skin];
        let is_lining =
            |uv: &[f32; 2]| (0.10..0.85).contains(&uv[0]) && (-0.14..-0.10).contains(&uv[1]);
        let lining = skin.uvs.iter().enumerate().filter(|(_, uv)| is_lining(uv));
        assert_eq!(
            skin.indices
                .iter()
                .filter(|&&i| is_lining(&skin.uvs[i as usize]))
                .count(),
            70 * 6
        );
        assert!(!a.parts[&HumanSurface::Skin].uvs.iter().any(is_lining));
        let bindings = b.activity_skin.as_ref().unwrap();
        for (i, _) in lining {
            assert_eq!(
                bindings.palette[bindings.parts[&HumanSurface::Skin][i] as usize].bones[0],
                4
            );
        }
    }
}

#[test]
fn fitted_profiles_recess_both_nares_and_keep_exterior_faces_oriented() {
    let body = reference();
    let labels = body.bone_hierarchy().0;
    let faces = body.faces_quads().data.as_chunks::<4>().0;
    let dominant = dominant_bones(body);
    let rotate = |p: &[f64]| Vec3::new(-p[0] as f32, p[2] as f32, p[1] as f32);
    let mut least_cosine = 1.0_f32;
    let mut smallest_depth = f32::INFINITY;
    let mut greatest_depth = 0.0_f32;
    let mut tested = 0;
    let mut max_protected_change = 0.0_f32;
    for seed in [
        3, 7, 29, 56, 67, 101, 139, 218, 331, 562, 711, 742, 808, 883, 972, 1007,
    ] {
        let person = actor(seed);
        let shape = morphology::phenotype(&person);
        let params: Vec<_> = body
            .metadata()
            .metadata
            .phenotype_labels
            .iter()
            .map(|n| shape.value(n))
            .collect();
        let rest = body
            .forward(AnnyInput {
                phenotype_inputs: Some(&params),
                ..default()
            })
            .unwrap();
        let joint = |name| {
            let i = labels.iter().position(|s| s == name).unwrap();
            let m = &rest.rest_bone_poses.data.as_chunks::<16>().0[i];
            rotate(&[m[3], m[7], m[11]])
        };
        let eyes = [joint("eye.L"), joint("eye.R")];
        let below_face = joint("head").y - 0.10;
        let mut base: Vec<_> = rest
            .rest_vertices
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| rotate(p))
            .collect();
        let (bottom, top) = base
            .iter()
            .map(|p| p.y)
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), y| {
                (lo.min(y), hi.max(y))
            });
        let world = person.stature / (top - bottom);
        let form = person.appearance.as_ref().unwrap().form.unwrap();
        let expression = person.pose_program.as_ref().unwrap().expression.unwrap();
        form.fit(
            &mut base,
            &body.faces_quads().data,
            eyes,
            (joint("upperleg01.L") + joint("upperleg01.R")) * 0.5,
            (joint("upperarm01.L") + joint("upperarm01.R")) * 0.5,
            expression,
        );
        let posed = |p: HeadProfile| {
            let mut v = base.clone();
            p.fit(body, &mut v, eyes);
            v
        };
        for s in [-1., 1.] {
            for t in [-1., 1.] {
                let settings = HeadProfile {
                    bridge_relief_m: s * 0.0046,
                    tip_lift_m: t * 0.0042,
                    nostril_depth_m: 0.0056,
                    ear_flare_m: s * 0.0065,
                    earlobe_drop_m: t * 0.006,
                    ear_asymmetry_m: t * 0.0015,
                };
                let full = posed(settings);
                let shallow = posed(HeadProfile {
                    nostril_depth_m: 0.0025,
                    ..settings
                });
                for [center, a, b, c] in [[395, 303, 322, 333], [7139, 7052, 7079, 7068]] {
                    let inward = (full[c] - full[a]).cross(full[b] - full[a]).normalize();
                    let travel = full[center] - shallow[center];
                    let measured = inward.dot(travel) * world;
                    assert!(
                        inward.y > 0.25 && measured > 0.001,
                        "seed {seed}, {inward:?}, {measured}"
                    );
                    assert!(travel.cross(inward).length() < 1e-6);
                    assert_eq!([a, b, c].map(|i| full[i]), [a, b, c].map(|i| shallow[i]));
                    smallest_depth = smallest_depth.min(measured);
                    greatest_depth = greatest_depth.max(measured);
                }
                // The side and underside landmarks here are on the installed mesh.
                assert!((full[164].z - base[164].z) * s < -0.0024);
                assert!((full[297].y - base[297].y) * t > 0.0022);
                assert!((full[5443].x - base[5443].x) * s > 0.0022);
                assert!((full[5404].y - base[5404].y) * t < -0.0018);
                for (face, q) in faces.iter().enumerate() {
                    let ids = q.map(|i| i as usize);
                    let protected = matches!(labels[dominant[ids[0]]].as_str(), "eye.L" | "eye.R")
                        || anatomy::mouth_region(face) != anatomy::MouthRegion::Skin;
                    for &i in &ids {
                        if protected || base[i].y < below_face {
                            max_protected_change =
                                max_protected_change.max(base[i].distance(full[i]));
                        }
                    }
                    for [a, b, c] in [[ids[0], ids[1], ids[2]], [ids[0], ids[2], ids[3]]] {
                        if [a, b, c].iter().all(|&i| base[i] == full[i]) {
                            continue;
                        }
                        let old = (base[b] - base[a]).cross(base[c] - base[a]);
                        if old.length_squared() < 1e-17 {
                            continue;
                        }
                        let new = (full[b] - full[a]).cross(full[c] - full[a]);
                        let alignment = old.normalize().dot(new.normalize_or_zero());
                        assert!(
                            alignment > 0.,
                            "seed {seed}, signs {s}/{t}, verts {a} {b} {c}, normal dot {alignment}"
                        );
                        least_cosine = least_cosine.min(alignment);
                        tested += 1;
                    }
                }
            }
        }
    }
    assert_eq!(max_protected_change, 0.);
    assert!(tested > 100_000);
    println!("{tested} deformed triangles across 16 fitted adults, minimum normal dot {least_cosine:.4}, measured additional nostril travel between limits {:.2}–{:.2} mm", smallest_depth*1000., greatest_depth*1000.);
}
