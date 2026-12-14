use super::*;
use crate::scene::procedural_indoor::humans::{form::OrbitForm, morphology};

#[test]
fn lash_root_pigment_preserves_existing_geometry_and_only_remaps_lid_skin() {
    let scene = crate::scene::procedural_indoor::layout::IndoorManifest::generate_with_humans(
        543,
        crate::scene::procedural_indoor::layout::IndoorLayout::Coworking,
        0.52,
        0,
        1.,
    )
    .unwrap();
    for person in scene.humans.iter().take(4) {
        let mut legacy = person.clone();
        legacy
            .appearance
            .as_mut()
            .unwrap()
            .face
            .complexion
            .as_mut()
            .unwrap()
            .pigment
            .as_mut()
            .unwrap()
            .lid_margins = None;
        for animated in [false, true] {
            let build = |h: &IndoorHuman| {
                if animated {
                    build_expressive(h)
                } else {
                    build_uncached(h, reference())
                }
            };
            let old = build(&legacy);
            let fitted = build(person);
            assert_eq!(old.parts.len(), fitted.parts.len());
            let mut remapped = 0;
            for (s, g) in &fitted.parts {
                let base = &old.parts[s];
                assert!(
                    g.positions == base.positions
                        && g.indices == base.indices
                        && g.normals == base.normals,
                    "{s:?}"
                );
                // Shading-crease splits can leave unused originals in the vertex
                // array. Count the actual drawn corners of the expected lid quads.
                for &index in &g.indices {
                    let (uv, original) = (&g.uvs[index as usize], &base.uvs[index as usize]);
                    if uv != original {
                        assert_eq!(*s, HumanSurface::Skin);
                        assert!((0.05..0.30).contains(&uv[0]) && (1.51..1.55).contains(&uv[1]));
                        remapped += 1;
                    }
                }
            }
            assert_eq!(remapped, 6 * eyelids::margins(reference()).len());
        }
    }
}

#[test]
fn glasses_and_irises_follow_fitted_eye_centres_in_static_and_motion_meshes() {
    use crate::scene::procedural_indoor::humans::eyes::tests::mesh_iris_diameter;
    for seed in [19, 67, 139, 331] {
        let mut person = actor(seed);
        person.glasses = true;
        let a = person.appearance.as_mut().unwrap();
        a.form
            .as_mut()
            .unwrap()
            .orbits
            .as_mut()
            .unwrap()
            .spacing_offset_m = 0.0064;
        let mut legacy = person.clone();
        legacy
            .appearance
            .as_mut()
            .unwrap()
            .form
            .as_mut()
            .unwrap()
            .orbits = None;
        for moving in [false, true] {
            let before = build_impl(
                &legacy,
                reference(),
                moving,
                moving.then_some(ActivityRig::Body),
            )
            .0;
            let after = build_impl(
                &person,
                reference(),
                moving,
                moving.then_some(ActivityRig::Body),
            )
            .0;
            assert_eq!(after.local_joints, before.local_joints);
            assert_eq!(after.local_head_rotation, before.local_head_rotation);
            let lateral = after.local_head_rotation * Vec3::X;
            let centres = |m: &HumanAssembly| {
                let lens = &m.parts[&HumanSurface::Lens];
                // Clear nose pads share this material. Only the optical
                // centre belongs to the full fan of radial lens triangles.
                let mut incident = vec![0; lens.positions.len()];
                for &i in &lens.indices {
                    incident[i as usize] += 1;
                }
                let mut points: Vec<_> = lens
                    .uvs
                    .iter()
                    .zip(&lens.positions)
                    .zip(incident)
                    .filter(|((uv, _), count)| **uv == [0., 0.] && *count >= 20)
                    .map(|((_, p), _)| Vec3::from_array(*p).dot(lateral))
                    .collect();
                points.sort_by(f32::total_cmp);
                assert_eq!(points.len(), 2);
                points
            };
            let lens = centres(&after);
            let original = centres(&before);
            let shifts = [lens[0] - original[0], lens[1] - original[1]];
            assert!(shifts[0] < -0.001 && shifts[1] > 0.001);
            let eye = &after.parts[&HumanSurface::Eye];
            let old = &before.parts[&HumanSurface::Eye];
            let middle = (original[0] + original[1]) * 0.5;
            for (p, q) in eye.positions.iter().zip(&old.positions) {
                let q = Vec3::from_array(*q);
                let side = usize::from(q.dot(lateral) > middle);
                let shift = (Vec3::from_array(*p) - q).dot(lateral);
                assert!((shift - shifts[side]).abs() < 1e-6, "{shift}, {shifts:?}");
            }
            let diameter = mesh_iris_diameter(eye);
            assert!((diameter - 2. * person.eye_optics().unwrap().iris_radius_m).abs() < 0.00007);
            for surface in [
                HumanSurface::Top,
                HumanSurface::Trousers,
                HumanSurface::Shoes,
            ] {
                assert!(
                    after.parts.get(&surface).map(|g| &g.positions)
                        == before.parts.get(&surface).map(|g| &g.positions),
                    "{surface:?}"
                );
            }
            // The temple is continuous with the face. A strand or a sideburn
            // attached there may refit, but eye spacing must not resize a cut.
            if let Some(hair) = after.parts.get(&HumanSurface::Hair) {
                let bounds = |g: &crate::scene::procedural_indoor::geometry::Geometry| {
                    g.positions.iter().copied().map(Vec3::from_array).fold(
                        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                        |(lo, hi), p| (lo.min(p), hi.max(p)),
                    )
                };
                let (a, b) = bounds(hair);
                let (c, d) = bounds(&before.parts[&HumanSurface::Hair]);
                let excursion = a.distance(c).max(b.distance(d));
                let eye_travel = shifts[0].abs().max(shifts[1].abs());
                assert!(excursion < eye_travel,
                    "seed {seed}, moving {moving}, hair bounds moved {excursion} m for {eye_travel} m eye travel");
            }
            if let Some(rig) = &after.activity_skin {
                for (i, uv) in after.parts[&HumanSurface::Skin].uvs.iter().enumerate() {
                    if (0.05..0.30).contains(&uv[0]) && (1.51..1.55).contains(&uv[1]) {
                        assert_eq!(
                            rig.palette[rig.parts[&HumanSurface::Skin][i] as usize].bones[0],
                            4
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn orbital_extremes_move_visible_corners_and_preserve_globes_and_face_winding() {
    let body = reference();
    let names = body.bone_hierarchy().0;
    let dominant = dominant_bones(body);
    let faces = &body.faces_quads().data;
    let quads = faces.as_chunks::<4>().0;
    let globes: Vec<_> = quads
        .iter()
        .map(|q| ["eye.L", "eye.R"].contains(&names[dominant[q[0] as usize]].as_str()))
        .collect();
    let rotate = |p: &[f64]| Vec3::new(-p[0] as f32, p[2] as f32, p[1] as f32);
    let mut min_dot = 1.0_f32;
    let mut min_rise = f32::INFINITY;
    let mut tested = 0_usize;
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
            .map(|name| shape.value(name))
            .collect();
        let rest = body
            .forward(AnnyInput {
                phenotype_inputs: Some(&params),
                ..default()
            })
            .unwrap();
        let joint = |name| {
            let i = names.iter().position(|s| s == name).unwrap();
            let m = &rest.rest_bone_poses.data.as_chunks::<16>().0[i];
            rotate(&[m[3], m[7], m[11]])
        };
        let eyes = [joint("eye.L"), joint("eye.R")];
        let scale = (eyes[0].distance(eyes[1]) / 0.064).clamp(0.65, 1.55);
        let mut skin: Vec<_> = rest
            .rest_vertices
            .data
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| rotate(p))
            .collect();
        let form = person.appearance.as_ref().unwrap().form.unwrap();
        let expression = person.pose_program.as_ref().unwrap().expression.unwrap();
        form.fit(
            &mut skin,
            faces,
            eyes,
            (joint("upperleg01.L") + joint("upperleg01.R")) * 0.5,
            (joint("upperarm01.L") + joint("upperarm01.R")) * 0.5,
            expression,
        );
        for opening in [[0.19, 0.075], [-0.035, 0.0]] {
            let mut base = skin.clone();
            eyelids::fit(body, &mut base, eyes, [opening; 2]);
            form.profile.unwrap().fit(body, &mut base, eyes);
            for spacing in [-0.0064, 0.0064] {
                let mut tilt_slopes = [[0.; 2]; 2];
                for (k, tilt) in [-0.135, 0.135].into_iter().enumerate() {
                    let config = OrbitForm {
                        spacing_offset_m: spacing,
                        outer_corner_tilt_rad: tilt,
                        tilt_asymmetry_rad: 0.022 * spacing.signum(),
                        upper_fullness_m: 0.0034,
                        lower_fullness_m: 0.0026,
                    };
                    let mut fit = base.clone();
                    let centres = config.fit(body, &mut fit, eyes, dominant);
                    assert!(
                        (centres[0].distance(centres[1])
                            - eyes[0].distance(eyes[1])
                            - spacing * scale)
                            .abs()
                            < 1e-6
                    );
                    for (n, &is_globe) in quads.iter().zip(&globes) {
                        let ids = n.map(|i| i as usize);
                        if is_globe {
                            let side = usize::from(names[dominant[ids[0]]] == "eye.R");
                            for i in ids {
                                assert!(
                                    ((fit[i] - centres[side]) - (base[i] - eyes[side])).length()
                                        < 1e-7
                                );
                            }
                        } else if ids.iter().any(|&i| fit[i] != base[i]) {
                            for t in [[0, 1, 2], [0, 2, 3]] {
                                let normal = |v: &[Vec3]| {
                                    let [a, b, c] = t.map(|j| v[ids[j]]);
                                    (b - a).cross(c - a)
                                };
                                let (a, b) = (normal(&base), normal(&fit));
                                if a.length_squared() < 1e-18 {
                                    continue;
                                }
                                let dot = a.normalize().dot(b.normalize());
                                assert!(
                                    dot > 0.,
                                    "seed {seed}, inverted orbital triangle {ids:?}, cosine {dot}"
                                );
                                min_dot = min_dot.min(dot);
                                tested += 1;
                            }
                        }
                    }
                    for (side, eye) in centres.into_iter().enumerate() {
                        let outward = (eye.x - centres[1 - side].x).signum();
                        let section = |offset: f32| {
                            super::form::visible_eye_section(
                                &fit,
                                faces,
                                &globes,
                                eye + Vec3::X * (scale * outward * offset),
                            )
                        };
                        let (inner, outer) = (section(-0.0055), section(0.0055));
                        assert!(
                            inner.0 > 0.0008 && outer.0 > 0.0008,
                            "occluded eye on seed {seed}, {inner:?} {outer:?}"
                        );
                        tilt_slopes[k][side] = outer.1 - inner.1;
                    }
                }
                for side in 0..2 {
                    let rise = tilt_slopes[1][side] - tilt_slopes[0][side];
                    assert!(rise > 0.001, "seed {seed}: visible canthal tilt {rise}");
                    min_rise = min_rise.min(rise);
                }
            }
        }
    }
    println!("{tested} changed skin triangles across 16 adult bodies and both aperture settings, minimum normal dot {min_dot:.4}, minimum visible outer-minus-inner rise change {:.2} mm", min_rise * 1000.);
}

#[test]
fn sampled_orbits_replay_independently_of_gaze_and_clothing() {
    use crate::scene::procedural_indoor::humans::form::SurfaceForm;
    let mut axes: [Vec<f64>; 12] = Default::default();
    for seed in 0..4096 {
        let p = actor(seed);
        let appearance = p.appearance.as_ref().unwrap();
        let form = appearance.form.unwrap();
        let o = form.orbits.unwrap();
        let margins = p.face_pigment().unwrap().lid_margins.unwrap();
        assert!(form.valid());
        assert_eq!(Some(o), SurfaceForm::sample(p.seed).orbits);
        for (a, x) in axes.iter_mut().zip([
            o.spacing_offset_m,
            o.outer_corner_tilt_rad,
            o.tilt_asymmetry_rad,
            o.upper_fullness_m,
            o.lower_fullness_m,
            margins[0],
            margins[1],
            form.lid_angles[0],
            p.stature,
            appearance.melanin,
            appearance.top[1],
            p.eye_optics().unwrap().iris_radius_m,
        ]) {
            a.push(x.into());
        }
    }
    let mut largest = 0.0_f64;
    for (i, a) in axes.iter().enumerate() {
        let centre = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let ma = centre(a);
        for b in &axes[..i] {
            let mb = centre(b);
            let (mut product, mut aa, mut bb) = (0., 0., 0.);
            for (&x, &y) in a.iter().zip(b) {
                product += (x - ma) * (y - mb);
                aa += (x - ma).powi(2);
                bb += (y - mb).powi(2);
            }
            largest = largest.max((product / (aa * bb).sqrt()).abs());
        }
    }
    assert!(largest < 0.09, "{largest}");
    for a in &mut axes {
        a.sort_by(f64::total_cmp);
    }
    let quantiles = axes.map(|a| [a[204], a[2048], a[3891]]);
    for (q, width) in quantiles
        .iter()
        .zip([0.008, 0.17, 0.026, 0.0028, 0.0021, 0.50, 0.29])
    {
        assert!(q[2] - q[0] > width, "{q:?}");
    }
    let mut f = SurfaceForm::sample(17);
    f.orbits.as_mut().unwrap().upper_fullness_m = f32::NAN;
    assert!(!f.valid());
    f.orbits = None;
    let json = serde_json::to_value(f).unwrap();
    assert!(json.get("orbits").is_none());
    assert_eq!(serde_json::from_value::<SurfaceForm>(json).unwrap(), f);
    let mut pigment = actor(17).face_pigment().unwrap();
    pigment.lid_margins = Some([f32::INFINITY, 0.]);
    assert!(!pigment.valid());
    pigment.lid_margins = None;
    let json = serde_json::to_value(pigment).unwrap();
    assert!(json.get("lid_margins").is_none());
    assert_eq!(
        serde_json::from_value::<crate::scene::procedural_indoor::humans::complexion::FacePigment>(
            json
        )
        .unwrap(),
        pigment
    );
    println!("4096 adults, spacing / canthal tilt / asymmetric tilt / upper and lower fullness / upper and lower root pigment P05-P50-P95 {:?}, largest absolute correlation across the seven controls, aperture, stature, skin tone, shirt green and iris size {largest:.4}", &quantiles[..7]);
}
