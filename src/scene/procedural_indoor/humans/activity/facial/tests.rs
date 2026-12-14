use super::*;

#[test]
fn expression_tracks_are_seekable_asymmetric_and_leave_quiet_intervals() {
    let mut blink_count = 0;
    let mut partial = 0;
    let mut double = 0;
    let mut quiet = 0;
    let mut open = 0;
    let mut distinct = std::collections::BTreeSet::new();
    for seed in 0..96 {
        let program = FacialMotion {
            seed,
            seconds: 16.,
            speaking: true,
            articulated: true,
        };
        let t = Track::new(program);
        let listen = Track::new(FacialMotion {
            speaking: false,
            ..program
        });
        let replay =
            Track::new(serde_json::from_str(&serde_json::to_string(&program).unwrap()).unwrap());
        assert!(program.valid());
        assert_eq!(
            t.at(0.).blink + t.at(0.).jaw + t.at(1.).blink + t.at(1.).jaw,
            0.
        );
        assert!(t.blinks.iter().all(|b| b.close < b.open));
        partial += t.blinks.iter().filter(|b| b.depth < 0.9).count();
        double += t
            .blinks
            .windows(2)
            .filter(|p| p[1].start - p[0].start < 1.)
            .count();
        blink_count += t.blinks.len();
        distinct.insert(t.blinks[0].start.to_bits());
        let mut asymmetric = false;
        for i in (0..320).rev() {
            let u = i as f32 / 320.;
            let a = t.at(u);
            assert_eq!(a, replay.at(u));
            assert_eq!(listen.at(u).jaw, 0.);
            assert_eq!(listen.at(u).rounding, 0.);
            assert_eq!(listen.at(u).blink, a.blink);
            assert!((0.0..=1.).contains(&a.jaw) && (0.0..=1.).contains(&a.blink));
            quiet += usize::from(a.jaw == 0.);
            open += usize::from(a.jaw > 0.30);
            asymmetric |= (a.brow[0] - a.brow[1]).abs() > 0.05;
        }
        assert!(asymmetric);
    }
    assert_eq!(distinct.len(), 96);
    assert!((280..510).contains(&blink_count) && partial > 10 && double > 8);
    assert!(quiet > 6500 && open > 2000);
    eprintln!("FACE_TRACK subjects=96 duration_s=16 blinks={blink_count} partial={partial} double={double} quiet={quiet} open={open}");
}

// Rasterize one vertical section through the actual eyelid and eye triangles.
// Measure only samples where the eyeball is the frontmost surface.
fn aperture(body: &HumanAssembly, f: &pose::Frame, eye: Vec3) -> f32 {
    let skin = body.activity_skin.as_ref().unwrap();
    let matrices: Vec<_> = skin.palette.iter().map(|b| b.matrix(f)).collect();
    let mut depth = [(f32::INFINITY, false); 121];
    let inverse = body.local_head_rotation.inverse();
    for surface in [
        HumanSurface::Skin,
        HumanSurface::Eye,
        HumanSurface::Iris,
        HumanSurface::Detail,
    ] {
        let Some(g) = body.parts.get(&surface) else {
            continue;
        };
        let ids = &skin.parts[&surface];
        let positions: Vec<_> = g
            .positions
            .iter()
            .zip(ids)
            .map(|(p, &i)| {
                inverse * (matrices[usize::from(i)].transform_point3(Vec3::from(*p)) - eye)
            })
            .collect();
        for tri in g.indices.as_chunks::<3>().0 {
            let [a, b, c] = [0, 1, 2].map(|i| positions[tri[i] as usize]);
            let (lo, hi) = (a.min(b).min(c), a.max(b).max(c));
            if lo.x > 0. || hi.x < 0. || lo.y > 0.012 || hi.y < -0.012 {
                continue;
            }
            let (ab, ac) = (b - a, c - a);
            let det = ab.truncate().perp_dot(ac.truncate());
            if det.abs() < 1e-10 {
                continue;
            }
            for (i, hit) in depth.iter_mut().enumerate() {
                let q = Vec2::new(-a.x, (i as f32 - 60.) * 0.0002 - a.y);
                let (u, v) = (
                    q.perp_dot(ac.truncate()) / det,
                    ab.truncate().perp_dot(q) / det,
                );
                if u.min(v) < 0. || u + v > 1. {
                    continue;
                }
                let z = a.z + u * ab.z + v * ac.z;
                if z < hit.0 {
                    *hit = (z, surface != HumanSurface::Skin);
                }
            }
        }
    }
    depth.iter().filter(|(_, eye)| *eye).count() as f32 * 0.0002
}

#[test]
fn fitted_blinks_cover_the_globe_and_lip_color_follows_the_jaw() {
    use crate::scene::procedural_indoor::humans::body;
    let mut closures = Vec::new();
    let mut corners_checked = 0;
    for seed in [3, 8, 14, 31, 77, 118, 241, 418] {
        let h = sample_person(
            seed,
            1,
            Vec3::ZERO,
            0.,
            HumanPoseKind::SeatedTalking,
            Some(0),
            false,
        );
        let body = body::build_expressive(&h);
        let rig = body.facial_rig.as_ref().unwrap();
        let f = pose::Frame {
            joints: body.local_joints.clone().try_into().unwrap(),
            bones: [Mat4::IDENTITY; 21],
            fingers: Default::default(),
            face: None,
            head: body.local_head_rotation,
        };
        let acted = |a| pose::Frame {
            face: Some(Box::new(rig.matrices(a, Mat4::IDENTITY))),
            ..f.clone()
        };
        let blink = acted(Action {
            blink: 1.,
            ..default()
        });
        let talk = acted(Action {
            jaw: 1.,
            smile: 0.7,
            brow: [-0.45, 0.8],
            ..default()
        });
        let skin = body.activity_skin.as_ref().unwrap();
        let geometry = &body.parts[&HumanSurface::Skin];
        let rest = &geometry.positions;
        let moved: Vec<_> = rest
            .iter()
            .zip(&skin.parts[&HumanSurface::Skin])
            .map(|(p, &i)| {
                skin.palette[usize::from(i)]
                    .matrix(&blink)
                    .transform_point3(Vec3::from(*p))
            })
            .collect();
        let span = rig.eyes[0].distance(rig.eyes[1]);
        for tri in geometry.indices.as_chunks::<3>().0 {
            let p = [0, 1, 2].map(|i| Vec3::from(rest[tri[i] as usize]));
            let q = [0, 1, 2].map(|i| moved[tri[i] as usize]);
            if (0..3).all(|i| p[i].distance_squared(q[i]) < 1e-12) {
                continue;
            }
            let mid = (p[0] + p[1] + p[2]) / 3.;
            if !rig.eyes.iter().any(|&eye| {
                let d = rig.head.inverse() * (mid - eye) / span;
                (0.17..0.34).contains(&d.x.abs()) && d.y.abs() < 0.11 && d.z.abs() < 0.40
            }) {
                continue;
            }
            let normal = |p: [Vec3; 3]| (p[1] - p[0]).cross(p[2] - p[0]);
            let (a, b) = (normal(p), normal(q));
            if a.length_squared() < 1e-17 {
                continue;
            }
            assert!(a.dot(b) > 0., "inverted corner on seed {seed}, {tri:?}");
            corners_checked += 1;
        }
        for &eye in &rig.eyes {
            let open = aperture(&body, &f, eye);
            let closed = aperture(&body, &blink, eye);
            eprintln!(
                "FACE_EYE seed={seed} open_mm={:.2} closed_mm={:.2} closure={:?}",
                1000. * open,
                1000. * closed,
                rig.closure
            );
            assert!(
                open > 0.002 && closed < open * 0.25,
                "seed {seed}, open {open}, closed {closed}"
            );
            closures.push(1. - closed / open);
        }
        let max_delta = |surface, frame: &pose::Frame| {
            body.parts.get(&surface).map_or(0., |g| {
                g.positions
                    .iter()
                    .zip(&skin.parts[&surface])
                    .map(|(p, &idx)| {
                        let p = Vec3::from(*p);
                        p.distance(
                            skin.palette[usize::from(idx)]
                                .matrix(frame)
                                .transform_point3(p),
                        )
                    })
                    .fold(0., f32::max)
            })
        };
        eprintln!(
            "FACE_SURFACE seed={seed} lip_mm={:.2} brow_mm={:.2} beard_mm={:.2}",
            max_delta(HumanSurface::Lip, &talk) * 1000.,
            max_delta(HumanSurface::Brow, &talk) * 1000.,
            max_delta(HumanSurface::FacialHair, &talk) * 1000.
        );
        // The lower central lip drops while the upper central lip stays
        // attached to the maxilla. Translating both lips would pass a
        // largest-motion check without ever opening the mouth.
        let center = (rig.eyes[0] + rig.eyes[1]) * 0.5;
        let mut drop_mm = Vec::new();
        let lip = &body.parts[&HumanSurface::Lip];
        for ((p, uv), &id) in lip
            .positions
            .iter()
            .zip(&lip.uvs)
            .zip(&skin.parts[&HumanSurface::Lip])
        {
            if super::super::super::oral::Tissue::chart(Vec2::from(*uv)).is_some() {
                continue;
            }
            let p = Vec3::from(*p);
            let local = rig.head.inverse() * (p - center);
            if local.x.abs() > 0.007 * rig.scale {
                continue;
            }
            let q = skin.palette[usize::from(id)]
                .matrix(&talk)
                .transform_point3(p);
            drop_mm.push((rig.head.inverse() * (p - q)).y * 1000.);
        }
        drop_mm.sort_by(f32::total_cmp);
        assert!(
            drop_mm.len() >= 10
                && drop_mm[drop_mm.len() / 8].abs() < 2.5
                && drop_mm[7 * drop_mm.len() / 8] > 4.,
            "seed {seed} parted lip motion {drop_mm:?}"
        );
        assert!(max_delta(HumanSurface::Lip, &talk) > 0.004);
        assert!(max_delta(HumanSurface::Brow, &talk) > 0.0003);
        for surface in [
            HumanSurface::Eye,
            HumanSurface::Iris,
            HumanSurface::Eyewear,
            HumanSurface::Lens,
        ] {
            assert!(
                max_delta(surface, &talk) < 1e-6 && max_delta(surface, &blink) < 1e-6,
                "rigid globe or glasses {surface:?}"
            );
        }
    }
    assert!(corners_checked > 100);
    eprintln!("FACE_CANTHI noninverted_triangles={corners_checked}");
    closures.sort_by(f32::total_cmp);
    eprintln!(
        "FACE_FIT eyes={} min_occlusion={:.3} median_occlusion={:.3}",
        closures.len(),
        closures[0],
        closures[closures.len() / 2]
    );
}

#[test]
fn speech_has_lip_closures_rounding_spread_and_independent_tongue_articulation() {
    let mut totals = [0; 4];
    for seed in 0..64 {
        let new = FacialMotion {
            seed,
            seconds: 16.,
            speaking: true,
            articulated: true,
        };
        let t = Track::new(new);
        let mut json = serde_json::to_value(new).unwrap();
        json.as_object_mut().unwrap().remove("articulated");
        let old = Track::new(serde_json::from_value(json).unwrap());
        let listen = Track::new(FacialMotion {
            speaking: false,
            ..new
        });
        for frame in 0..320 {
            let u = frame as f32 / 320.;
            let a = t.at(u);
            let prior = old.at(u);
            let quiet = listen.at(u);
            assert_eq!(a.blink, prior.blink);
            assert_eq!((prior.tongue, prior.upper_lip_lift), (0., 0.));
            assert_eq!(
                (quiet.tongue, quiet.upper_lip_lift, quiet.jaw),
                (0., 0., 0.)
            );
            if a.brow.iter().any(|v| v.abs() > 0.12) {
                totals[0] +=
                    usize::from(a.jaw < 0.01 && a.rounding < 0.01 && a.upper_lip_lift < 0.01);
                totals[1] += usize::from(a.rounding > 0.3 && a.upper_lip_lift < 0.1);
                totals[2] += usize::from(a.upper_lip_lift > 0.3 && a.rounding < 0.12);
                totals[3] += usize::from(a.tongue > 0.3 && a.jaw > 0.13);
            }
            assert_eq!(a, t.at(u));
        }
    }
    assert!(totals.iter().all(|v| *v > 100), "{totals:?}");
    eprintln!("ORAL_SPEECH tracks=64 observed_closed_rounded_spread_tip={totals:?}");
}

#[test]
fn ongoing_expression_is_a_slice_of_one_long_performance() {
    let mut edges = [[0usize; 3]; 2];
    let mut blink = [0; 2];
    // A short clip can start within one blink or remark and finish within
    // another. Extending it must not move or truncate an earlier event.
    for seed in 0..512 {
        let program = FacialMotion {
            seed,
            seconds: 1.95,
            speaking: seed % 2 == 0,
            articulated: true,
        };
        let clip = Track::ongoing(program);
        let reference = Track::new(FacialMotion {
            seconds: 60.,
            ..program
        });
        for i in 0..=39 {
            let t = i as f32 / 39.;
            let a = clip.at(t);
            assert_eq!(a, reference.at_seconds(clip.lead + t * program.seconds));
            if !program.speaking {
                assert_eq!((a.jaw, a.rounding, a.tongue), (0., 0., 0.));
            }
            if i == 0 || i == 39 {
                let edge = usize::from(i == 39);
                blink[edge] += usize::from(a.blink > 0.5);
                let group = if program.speaking { 0 } else { 1 };
                edges[edge][group] += usize::from(a != Action::default());
                edges[edge][2] += usize::from(a.jaw > 0.08);
            }
        }
    }
    eprintln!("ONGOING_FACE selected_256_each_speaking_listening_and_open_jaw={edges:?} blink_of_512={blink:?}");
    for [speaking, listening, speaking_open] in edges {
        assert!((110..240).contains(&speaking));
        assert!((65..205).contains(&listening));
        assert!((30..190).contains(&speaking_open));
    }
    assert!(blink.iter().all(|n| (4..48).contains(n)));
}

mod aperture;

#[test]
fn smiling_eyes_follow_a_phrase_instead_of_each_vowel() {
    let mut warm = 0;
    let mut quiet = 0;
    for seed in 0..64 {
        let t = Track::new(FacialMotion {
            seed,
            seconds: 12.,
            speaking: true,
            articulated: true,
        });
        for b in &t.accents {
            let at = |u| t.at_seconds(b.start + u * b.duration);
            let action = at(0.5);
            assert!((0.0..=1.).contains(&action.squint));
            if b.smile < 0.09 {
                assert_eq!(action.squint, 0.);
            }
            if b.smile > 0.62 {
                warm += usize::from(action.squint > 0.54);
                quiet += usize::from(action.squint == 0.);
            }
            assert_eq!(at(0.25).squint, at(0.70).squint);
            assert!(at(0.08).squint <= action.squint && at(0.94).squint <= action.squint);
        }
    }
    assert!(warm >= 8 && quiet >= 4, "{warm} warm vs {quiet} quiet");
}
