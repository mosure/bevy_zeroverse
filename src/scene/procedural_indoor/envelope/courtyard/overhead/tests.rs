use super::*;
use crate::scene::procedural_indoor::materials;

#[test]
fn courtyard_wings_have_recessed_panes_on_a_full_slab_within_budget() {
    let mut levels = [0; 2];
    let mut faces = [0; 4];
    let mut peak = 0;
    let mut screened = 0;
    let mut varied = 0;
    let mut plots = vec![];
    for seed in 0..256 {
        let mut s =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 0, 0.)
                .unwrap();
        let Some(plan @ Overhead::Wing(w)) = Overhead::for_scene(&s) else {
            continue;
        };
        let size = s.room_size;
        let r = s.envelope.as_ref().unwrap().courtyard.unwrap();
        let [lo, _, hi, _] = w.footprint();
        let half = size.xz() * 0.5;
        assert!(lo.cmpge(-half - 1e-5).all() && hi.cmple(half + 1e-5).all());
        assert!(!r.overlaps(lo - 0.08, hi + 0.08));
        assert!(w.depth >= 2.7 && w.width >= 5.);
        assert_eq!(w.origin.y, size.y + r.slab_m);
        let idx = [Vec3::Z, Vec3::NEG_X, Vec3::NEG_Z, Vec3::X]
            .iter()
            .position(|&n| n == w.normal)
            .unwrap();
        assert!(r.galleries(size)[idx]);
        levels[w.levels - 1] += 1;
        faces[idx] += 1;
        let mut a = Assembly::default();
        plan.build(&mut a);
        let mut near_panes = 0;
        let mut drops = std::collections::BTreeSet::new();
        let mut weights = 0;
        let mut panels = 0;
        let mut tris = 0;
        for ((surface, key), g) in &a.parts {
            let slot = materials::finish_slot(*surface, key).unwrap();
            assert!(materials::registered_finish(*surface, slot));
            if key.starts_with("blinds#") {
                let (panes, rest) = g.positions.as_chunks::<4>();
                assert!(rest.is_empty());
                for panel in panes {
                    let y = panel.iter().map(|v| v[1]);
                    let h = y.clone().fold(f32::MIN, f32::max) - y.fold(f32::MAX, f32::min);
                    match surface {
                        Surface::FabricAlt => {
                            assert!(h > 0.045 && h < w.pitch);
                            drops.insert((h * 100.).round() as usize);
                            panels += 1;
                        }
                        Surface::Metal if h == 0. => weights += 1,
                        Surface::Metal => assert!((h - 0.028).abs() < 1e-5),
                        _ => panic!("unexpected screen finish"),
                    }
                }
            }
            for (&v, &n) in g.positions.iter().zip(&g.normals) {
                let p = Vec3::from(v);
                assert!(p.xz().cmpge(lo - 1e-5).all() && p.xz().cmple(hi + 1e-5).all());
                assert!(p.y >= w.origin.y - 1e-5 && p.y <= w.origin.y + w.height() + 1e-5);
                if *surface == Surface::Glass && Vec3::from(n).dot(w.normal) > 0.99 {
                    let inset = (w.origin - p).dot(w.normal);
                    assert!((0.07..0.26).contains(&inset));
                    near_panes += 1;
                }
            }
            for tri in g.indices.as_chunks::<3>().0 {
                let [a, b, c] = tri.map(|i| Vec3::from(g.positions[i as usize]));
                let normal = (b - a).cross(c - a);
                assert!(
                    normal.dot(Vec3::from(g.normals[tri[0] as usize])) > 1e-8,
                    "{seed} {tri:?}"
                );
                tris += 1;
            }
        }
        assert!(near_panes >= 8 * w.levels);
        assert_eq!(weights, panels);
        screened += usize::from(panels > 0);
        varied += usize::from(drops.len() > 1);
        peak = peak.max(tris);
        if faces[idx] <= 3 {
            check_shade(&r, size, &plan, w);
            plots.push(seed);
        }
        if levels[w.levels - 1] <= 2 {
            let rig =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Courtyard, 0.65, 3, 0.5)
                    .unwrap();
            assert!(matches!(Overhead::for_scene(&rig), Some(Overhead::Wing(other)) if other == w));
        }
        s.generator_version = OPEN_EDGE_VERSION - 1;
        assert!(Overhead::for_scene(&s).is_none());
    }
    eprintln!("courtyard upper floors {levels:?} / 256, elevations {faces:?}, peak {peak} triangles, seeds {plots:?}");
    assert!(faces.iter().all(|&n| n > 1) && levels.iter().all(|&n| n > 5) && peak < 1450);
    assert!(varied > 20 && screened + 8 < levels.iter().sum::<usize>());
}

fn check_shade(r: &CourtyardRoof, size: Vec3, cover: &Overhead, w: Wing) {
    // Independent dense ray integration on the metering plane. For a solid
    // whose windows are sealed at the back of their rebates, a ray can enter
    // a reveal but can never reach the sky through it.
    const N: usize = 83;
    let [lo, _, hi, _] = w.footprint();
    let min = lo.extend(w.origin.y).xzy();
    let max = hi.extend(w.origin.y + w.height()).xzy();
    for delta in [
        Vec3::Y,
        Vec3::Y - w.normal * 0.61,
        Vec3::Y - w.normal * 1.2,
        Vec3::Y + w.normal,
        Vec3::new(-0.38, 1., 0.72),
        Vec3::new(0.76, 1., -0.42),
    ] {
        let mut lit = 0;
        for i in 0..N * N {
            let uv = (Vec2::new((i % N) as f32, (i / N) as f32) + 0.5) / N as f32;
            let p = ((uv - 0.5) * size.xz()).extend(0.75).xzy();
            // A ray exiting a side wall never reaches the metered roof.
            // The wall opening contributes separately in domain::exposure.
            let top = p + delta * (w.origin.y - p.y);
            if top.xz().abs().cmplt(size.xz() * 0.5).all()
                && r.ray_hit_before(size, p, delta, 24.).is_none()
                && !segment_hits_box(p, p + 24. * delta, min, max)
            {
                lit += 1;
            }
        }
        let meter = r.lit_fraction(size, delta, Some(cover));
        let reference = lit as f32 / (N * N) as f32;
        assert!(
            (meter - reference).abs() <= 0.024,
            "{w:?} {delta}: {meter} vs {reference}"
        );
    }
    assert_eq!(
        r.lit_fraction(size, Vec3::Y, Some(cover)),
        r.lit_fraction(size, Vec3::Y, None)
    );
    assert!(
        r.daylight_factors(size, Vec3::Y, Some(cover)).x
            < r.daylight_factors(size, Vec3::Y, None).x
    );
}
