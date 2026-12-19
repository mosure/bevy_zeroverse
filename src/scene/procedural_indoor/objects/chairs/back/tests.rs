use super::*;
use crate::scene::procedural_indoor::objects::audit;

/// Orthographic intersections with the finished triangles. +Z points away
/// from a seated occupant. Empty pixels retain an inverted depth interval.
fn sections(g: &Geometry, size: Vec2, n: usize) -> Vec<[f32; 2]> {
    sections_from(g, size, n, Vec3::ZERO, Quat::IDENTITY)
}

fn sections_from(g: &Geometry, size: Vec2, n: usize, origin: Vec3, to_view: Quat) -> Vec<[f32; 2]> {
    let mut depths = vec![[f32::INFINITY, f32::NEG_INFINITY]; n * n];
    for triangle in g.indices.as_chunks::<3>().0 {
        let v = triangle.map(|i| to_view * (Vec3::from_array(g.positions[i as usize]) - origin));
        let [a, b, c] = v.map(|p| (p.xy() / size + Vec2::new(0.5, 0.)) * n as f32);
        let det = (b - a).perp_dot(c - a);
        if det.abs() < 1e-7 {
            continue;
        }
        let lo = a.min(b).min(c).floor().max(Vec2::ZERO).as_uvec2();
        let hi = a
            .max(b)
            .max(c)
            .ceil()
            .min(Vec2::splat(n as f32 - 1.))
            .as_uvec2();
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let q = Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - a;
                let u = q.perp_dot(c - a) / det;
                let w = (b - a).perp_dot(q) / det;
                if u.min(w) < 0. || u + w > 1. {
                    continue;
                }
                let z = v[0].z + u * (v[1].z - v[0].z) + w * (v[2].z - v[0].z);
                let d = &mut depths[y as usize * n + x as usize];
                d[0] = d[0].min(z);
                d[1] = d[1].max(z);
            }
        }
    }
    depths
}

/// Each distinct pad, lobe or slat in the projected cover needs a rear fitting.
fn connected_pieces(cover: &[[f32; 2]], frame: &[[f32; 2]], n: usize) -> Vec<bool> {
    let mut visited: Vec<_> = cover.iter().map(|d| !d[0].is_finite()).collect();
    let mut result = Vec::new();
    let mut stack = Vec::new();
    for start in 0..cover.len() {
        if visited[start] {
            continue;
        }
        stack.push(start);
        visited[start] = true;
        let mut supported = false;
        while let Some(i) = stack.pop() {
            let [near, far] = frame[i];
            supported |= near <= cover[i][1] + 0.0015 && far >= cover[i][1] - 0.0015;
            for j in [
                (i % n > 0).then(|| i - 1),
                (i % n + 1 < n).then_some(i + 1),
                (i >= n).then(|| i - n),
                (i + n < cover.len()).then_some(i + n),
            ]
            .into_iter()
            .flatten()
            {
                if !visited[j] {
                    visited[j] = true;
                    stack.push(j);
                }
            }
        }
        result.push(supported);
    }
    result
}

#[test]
fn fittings_touch_each_separate_panel_and_never_cross_the_user_facing_skin() {
    let n = 128;
    let mut old_failures = [0; 7];
    let mut supported = 0;
    let mut before = 0;
    for kind in 3..=9 {
        for seed in 0..24 {
            let o = audit::fixture(ObjectKind::Chair, seed);
            let mut p = parameters(&o);
            p.back_construction = kind;
            p.frame_surface = Surface::Metal;
            p.back_surface = Surface::Fabric;
            let w = 0.27 + 0.25 * ((seed * 13 % 24) as f32 / 23.);
            let h = 0.18 + 0.41 * ((seed * 7 % 24) as f32 / 23.);
            let field = Vec2::new(1.30 * w, h * 1.02);
            let mut skins = Vec::new();
            for version in [
                FITTED_FRAME_VERSION - 1,
                FITTED_FRAME_VERSION,
                slats::VERSION,
            ] {
                let mut a = Assembly::default();
                panel_back(&mut a, &p, w, h, Transform::IDENTITY, version);
                let skin = sections(a.part(p.back_surface, "chair"), field, n);
                let metal = sections(a.part(p.frame_surface, "chair"), field, n);
                let pierced = skin
                    .iter()
                    .zip(&metal)
                    .filter(|(s, m)| s[0].is_finite() && m[0] < s[0] - 0.00025)
                    .count();
                if version >= FITTED_FRAME_VERSION {
                    if version < slats::VERSION || !matches!(kind, 3..=5 | 8) {
                        assert_eq!(skins, skin, "the upholstered surface moved, {kind}/{seed}");
                    }
                    assert_eq!(pierced, 0, "visible hardware on front of {kind}/{seed}");
                    if kind == 9 {
                        // Between the two crossbars, open slots should read
                        // right through. Look at every frame sample in a
                        // transverse cut through the middle of the back.
                        let row = n * (n / 2);
                        let mut upright = false;
                        for i in row..row + n {
                            if metal[i][0].is_finite() {
                                upright = true;
                                assert!(skin[i][0].is_finite(), "upright in an open slot {seed}");
                            }
                        }
                        assert!(upright);
                    }
                    let contacts = connected_pieces(&skin, &metal, n);
                    assert!(
                        contacts.len() >= 2 && contacts.iter().all(|c| *c),
                        "missing rear connection {kind}/{seed} {contacts:?}"
                    );
                    supported += contacts.len();
                } else {
                    skins = skin;
                    old_failures[(kind - 3) as usize] += usize::from(pierced > 0);
                    before += pierced;
                }
            }
        }
    }
    // The reference must actually reproduce the observed defect.
    assert!(old_failures.iter().sum::<usize>() > 50, "{old_failures:?}");
    println!("168 archived and 336 fitted backs: prior punctures by construction {old_failures:?}, {before} exposed front samples, {supported} separately supported fitted pieces");
}

#[test]
fn headrest_posts_bridge_the_actual_neck_gap_for_all_pad_styles() {
    for seed in 0..48 {
        let o = audit::fixture(ObjectKind::Chair, seed);
        let mut p = parameters(&o);
        p.back_surface = Surface::Fabric;
        p.frame_surface = Surface::Metal;
        let h = 0.36;
        let tf = Transform::IDENTITY;
        let mut a = Assembly::default();
        p.back_construction = 3 + (seed % 7) as u8;
        let rim = panel_back(&mut a, &p, 0.44, h, tf, FITTED_FRAME_VERSION).crown;
        for style in 0..3 {
            p.headrest_style = style;
            let mut upper = Assembly::default();
            super::super::upper::headrest(&mut upper, &p, 0.49, h, tf, Some(rim));
            let posts = upper.part(Surface::Chrome, "chair").clone();
            let pad = upper.part(Surface::Fabric, "chair");
            let head = sections(pad, Vec2::new(0.52, 0.75), 160);
            let poles = sections(&posts, Vec2::new(0.52, 0.75), 160);
            assert!(
                head.iter()
                    .zip(poles)
                    .all(|(p, t)| !p[0].is_finite() || t[0] >= p[0] - 0.00025),
                "post visible through head pad {seed}/{style}"
            );
            for root in rim {
                assert!(
                    posts
                        .positions
                        .iter()
                        .map(|v| Vec3::from_array(*v))
                        .any(|v| v.distance(root) < 0.009),
                    "unsupported post {seed}/{style}"
                );
            }
            // Probe the middle of each top cap into the actual lower pad surface.
            for post in posts.indices.chunks_exact(posts.indices.len() / 2) {
                let top = Vec3::from_array(posts.positions[post[post.len() - 3] as usize]);
                let hits = super::super::tests::vertical_intersections([&*pad], top.xz());
                assert!(
                    hits.len() == 2
                        && hits[0] <= top.y
                        && top.y <= hits[1]
                        && top.y - hits[0] < 0.014,
                    "disconnected head pad {seed}/{style} {top} / {hits:?}"
                );
            }
        }
    }
}

#[test]
fn complete_back_assemblies_hide_their_hardware_in_frontal_and_oblique_views() {
    // Keep the pan-to-back stays, all brackets and the headrest in this test.
    // Armrests are legitimately in front of the back. Using the installed back
    // assembly also lets us check a frame and cover ordered in the same finish.
    let n = 120;
    let mut constructions = std::collections::BTreeSet::new();
    let mut views = 0;
    for version in [FITTED_FRAME_VERSION, slats::VERSION] {
        for family in [0, 1, 2, 3, 4, 5, 9] {
            for seed in 0..48 {
                let mut o = audit::fixture(ObjectKind::Chair, seed);
                o.variant = family;
                let mut p = parameters(&o);
                if p.back_construction < 2 {
                    continue;
                }
                p.back_surface = Surface::Fabric;
                let pan = Vec2::new(
                    o.size.x * p.seat_width_fraction,
                    o.size.z * p.seat_depth_fraction,
                );
                let width = pan.x * p.back_width_fraction;
                let height = if p.headrest { 0.37 } else { 0.46 };
                let tf = Transform::from_xyz(0., 0.60, 0.095)
                    .with_rotation(Quat::from_rotation_x(p.recline));
                let mut a = Assembly::default();
                Backrest {
                    size: Vec2::new(width, height),
                    pose: tf,
                }
                .install(&mut a, &o, &p, version, pan, p.seat_height_m - 0.081);
                let skin = a
                    .parts
                    .remove(&(Surface::Fabric, "chair".to_owned()))
                    .unwrap();
                let mut hardware = Geometry::default();
                for (_, g) in a.parts {
                    hardware.append(g);
                }
                for yaw in [-32.0_f32, 0., 32.] {
                    let to_view = (Quat::from_rotation_y(yaw.to_radians())
                        * Quat::from_rotation_x(0.06))
                    .inverse();
                    let size = Vec2::new(width * 1.45, height + 0.30);
                    let face = sections_from(&skin, size, n, tf.translation, to_view);
                    let metal = sections_from(&hardware, size, n, tf.translation, to_view);
                    // Exclude one sample along each silhouette. A visible rod in
                    // a gap projects against the far edge of an adjoining slat at an angle.
                    for y in 1..n - 1 {
                        for x in 1..n - 1 {
                            let i = y * n + x;
                            if [i, i - 1, i + 1, i - n, i + n]
                                .iter()
                                .all(|&j| face[j][0].is_finite())
                            {
                                assert!(metal[i][0]>=face[i][0]-0.0003,
                            "hardware on front face (generator {version}): family {family} seed {seed} back {} head {} yaw {yaw} pixel {x},{y} skin {:?} hardware {:?}",p.back_construction,p.headrest,face[i],metal[i]);
                            }
                        }
                    }
                    views += 1;
                }
                constructions.insert(p.back_construction);
            }
        }
    }
    assert_eq!(constructions, (2..=9).collect());
    println!("Finished backs and seat-to-back stays in {views} occupant-side views");
}

// A local archive comparison can run this digest against an independently
// built previous generator on the same machine (float math is target specific).
fn mesh_digest(mut build: impl FnMut(&IndoorObject) -> Assembly) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut digest = DefaultHasher::new();
    for family in 0..=12 {
        for seed in 0..16 {
            let mut o = audit::fixture(ObjectKind::Chair, seed);
            o.variant = family;
            for ((surface, label), mesh) in build(&o).parts {
                (surface as usize, label).hash(&mut digest);
                for v in mesh.positions.iter().chain(&mesh.normals) {
                    v.map(f32::to_bits).hash(&mut digest);
                }
                for uv in mesh.uvs {
                    uv.map(f32::to_bits).hash(&mut digest);
                }
                mesh.indices.hash(&mut digest);
            }
        }
    }
    digest.finish()
}

/// Same object, dimensions, materials and camera for both constructions.
#[test]
#[ignore = "writes matched mesh previews and times local CPU chair construction"]
fn matched_construction_review() {
    use crate::scene::procedural_indoor::{geometry::preview, objects::build_object_at_version};
    use std::{hint::black_box, path::Path, time::Instant};
    let path =
        std::env::var("CHAIR_REVIEW_DIR").expect("set CHAIR_REVIEW_DIR for local review files");
    let path = Path::new(&path);
    std::fs::create_dir_all(path).unwrap();
    let versions = [FITTED_FRAME_VERSION - 1, FITTED_FRAME_VERSION];
    let mut chairs = Vec::new();
    for variant in 0..=12 {
        for seed in 0..64 {
            let mut o = audit::fixture(ObjectKind::Chair, seed);
            o.variant = variant;
            let size = footprint(variant, seed / 4, seed);
            o.size = Vec3::new(size.x, 0.87 + 0.22 * (seed % 9) as f32 / 8., size.y);
            if matches!(variant, 5 | 9) {
                o.size.y = 1.18 + 0.15 * (seed % 9) as f32 / 8.;
            }
            if matches!(variant, 6 | 7) {
                o.size.y = stool::fitted_envelope(&o, None);
            }
            if variant == 8 {
                o.size = Vec3::new(0.99, 1.09, 0.98);
            }
            if variant >= 10 {
                o.size = Vec3::new(0.66, 0.98, 0.68);
            }
            chairs.push(o);
        }
    }
    let mut stats = Vec::new();
    for (model, kind) in ["bands", "split", "slats", "headrest", "stool", "lecture"]
        .into_iter()
        .zip([4, 6, 9, 0, 0, 0])
    {
        let o = chairs
            .iter()
            .filter(|o| {
                let p = parameters(o);
                match model {
                    "stool" => o.variant == 7 && !is_backless(o),
                    "lecture" => o.variant == 11 && !is_folded(o),
                    "headrest" => matches!(o.variant, 5 | 9) && p.headrest && p.headrest_style != 0,
                    _ => o.variant < 6 && p.back_construction == kind,
                }
            })
            .max_by(|a, b| parameters(a).curvature.total_cmp(&parameters(b).curvature))
            .unwrap();
        for version in versions {
            let a = build_object_at_version(o, None, version);
            for (view, dir) in [
                ("straight", Vec3::new(0., 0.025, -1.)),
                ("front", Vec3::new(0.51, 0.16, -1.)),
                ("rear", Vec3::new(-0.45, 0.11, 1.)),
            ] {
                let h = o.size.y;
                preview::orthographic(&a, Vec3::new(0., 0.54 * h, 0.), h * 1.10, 400, dir)
                    .save(path.join(format!("{model}-{view}-{version}.png")))
                    .unwrap();
            }
        }
        stats.push(serde_json::json!({"model":model,"family":o.variant,"seed":o.seed,"size_m":o.size.to_array()}));
    }
    let mut times = [Vec::new(), Vec::new()];
    let mut totals = [[0usize; 2]; 2];
    for pair in 0..7 {
        for k in [pair % 2, 1 - pair % 2] {
            let start = Instant::now();
            let mut sum = [0; 2];
            for o in &chairs {
                let a = black_box(build_object_at_version(black_box(o), None, versions[k]));
                sum[0] += a.parts.values().map(|g| g.indices.len() / 3).sum::<usize>();
                sum[1] += a.parts.len();
            }
            let duration = start.elapsed();
            if pair > 0 {
                times[k].push(duration.as_secs_f64() * 1000.);
            }
            totals[k] = sum;
        }
    }
    let archived = mesh_digest(|o| build_object_at_version(o, None, versions[0]));
    let receipt = serde_json::json!({"versions":versions, "archive_mesh_digest": format!("{archived:016x}"),"chairs":chairs.len(),"triangle_and_batch_totals":totals,"warm_build_ms":times,"examples":stats});
    std::fs::write(
        path.join("sampling.json"),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();
    println!("{receipt}");
}
