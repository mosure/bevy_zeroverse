use super::*;
use crate::scene::procedural_indoor::{
    layout::{IndoorLayout, IndoorManifest},
    materials::{art::mural::Mural, wall::feature_edges},
};
use std::collections::BTreeSet;

#[test]
fn opposing_edges_match_exactly_across_springs_crown_and_window_rows() {
    // A window across from a painted arch cuts the wall into several
    // horizontal strips. Neither cutting only at the springs nor leaving
    // a long edge below the sill is sufficient for raster coverage.
    let arch = Arch {
        span: Vec2::new(-3.38, -0.58),
        head: 2.82,
        rise: 1.22,
    };
    let window = (Vec2::new(0.12, 0.76), Vec2::new(2.42, 2.47));
    let (l, r, b, t) = (-4., 3.26, 0., 3.52);
    for field in [
        Field::Dado(1.11),
        Field::Upper(2.47),
        Field::Stripe(Vec2::new(0.38, 2.13)),
        Field::Bay(arch.span),
        Field::Arch(arch),
    ] {
        let mut front = Front::default();
        for (x, y, end, top) in [
            (l, b, r, window.0.y),
            (l, window.0.y, window.0.x, window.1.y),
            (window.1.x, window.0.y, r, window.1.y),
            (l, window.1.y, r, t),
        ] {
            let rect = [
                Vec2::new(x, y),
                Vec2::new(end, y),
                Vec2::new(end, top),
                Vec2::new(x, top),
            ];
            partition(&rect, field, |p, ink| front.add(p, ink));
        }
        if let Field::Arch(a) = field {
            fill_arch(a, b, |p, ink| front.add(&p, ink));
        }
        let mut edges = Vec::new();
        let mut area = 0.;
        front.finish(|p, _| {
            assert!(polygon::area(&p) > 0.);
            area += polygon::area(&p);
            edges.extend(polygon::edges(&p));
        });
        let expected = (r - l) * (t - b) - (window.1 - window.0).element_product();
        assert!((area - expected).abs() < 0.00002);
        for &(a, b) in &edges {
            let border = |lo: Vec2, hi: Vec2| {
                (0..2).any(|axis| {
                    let other = 1 - axis;
                    a[axis] == b[axis]
                        && (a[axis] == lo[axis] || a[axis] == hi[axis])
                        && a[other].min(b[other]) >= lo[other]
                        && a[other].max(b[other]) <= hi[other]
                })
            };
            if border(Vec2::new(l, 0.), Vec2::new(r, t)) || border(window.0, window.1) {
                continue;
            }
            assert_eq!(
                edges.iter().filter(|&&e| e == (b, a)).count(),
                1,
                "{a:?} to {b:?}"
            );
        }
    }
}

#[test]
fn every_colour_has_one_owner_even_on_a_clipped_gable() {
    let arch = Arch {
        span: Vec2::new(-2.27, 0.89),
        head: 2.81,
        rise: 1.47,
    };
    let source = [
        Vec2::new(-4.72, 0.736),
        Vec2::new(3.83, 0.736),
        Vec2::new(3.83, 2.74),
        Vec2::new(-2.2, 3.43),
        Vec2::new(-4.72, 3.43),
    ];
    for field in [
        Field::Whole,
        Field::Dado(1.1),
        Field::Upper(1.98),
        Field::Stripe(Vec2::new(1.25, 2.14)),
        Field::Bay(Vec2::new(-1.47, 3.83)),
        Field::Arch(arch),
    ] {
        let mut fragments = Vec::new();
        partition(&source, field, |p, ink| {
            assert!(polygon::area(p) > 0.);
            fragments.push((p.to_vec(), ink));
        });
        if let Field::Arch(a) = field {
            fill_arch(a, source[0].y, |p, ink| {
                assert!(polygon::area(&p) > 0.);
                fragments.push((p.to_vec(), ink));
            });
        }
        assert!(fragments.len() <= 36);
        let area = fragments.iter().map(|(p, _)| polygon::area(p)).sum::<f32>();
        assert!((area - polygon::area(&source)).abs() < 1e-5);
        for j in 0..61 {
            for i in 0..105 {
                let p = Vec2::new(-4.704 + 0.081 * i as f32, 0.759 + j as f32 * 0.0441);
                if !polygon::contains(&source, p, 0.) {
                    continue;
                }
                let expected = match field {
                    Field::Whole => true,
                    Field::Dado(y) => p.y < y,
                    Field::Upper(y) => p.y > y,
                    Field::Stripe(y) => p.y > y.x && p.y < y.y,
                    Field::Bay(x) => p.x > x.x && p.x < x.y,
                    Field::Arch(a) => {
                        p.x > a.span.x
                            && p.x < a.span.y
                            && a.chords().all(|(l, r)| (r - l).perp_dot(p - l) < 0.)
                    }
                };
                let mut owner = fragments
                    .iter()
                    .filter(|(q, _)| polygon::contains(q, p, 0.))
                    .map(|(_, ink)| *ink);
                assert_eq!(owner.next(), Some(expected), "{p:?}");
                assert_eq!(owner.next(), None, "double-covered point {p:?}");
            }
        }
    }
}

#[test]
fn divisions_leave_windows_dados_reveals_and_exterior_faces_intact() {
    use super::super::{wall, Assembly, Surface};
    let mut counts = [0usize; 6];
    let (mut apertures, mut sloped, mut lined, mut printed) = (0, 0, 0, 0);
    let mut layouts = BTreeSet::new();
    for seed in 7_500_000..7_500_256 {
        let mut s =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        let m = Mural::sample(&s);
        for edge in feature_edges(&s) {
            if m.is_some_and(|m| m.edge == edge) {
                continue;
            }
            let field = Field::for_wall(&s, edge);
            let index = match field {
                Field::Whole => 0,
                Field::Dado(_) => 1,
                Field::Upper(_) => 2,
                Field::Stripe(_) => 3,
                Field::Bay(_) => 4,
                Field::Arch(_) => 5,
            };
            counts[index] += 1;
            let version = s.generator_version;
            s.generator_version = 564;
            assert!(matches!(Field::for_wall(&s, edge), Field::Whole));
            s.generator_version = version;
            if index == 0 {
                continue;
            }
            let env = s.envelope.as_ref().unwrap();
            let w = env.walls.iter().find(|w| w.edge == edge).unwrap();
            let tf = env.wall_transform(edge);
            let z = tf.rotation * bevy::math::Vec3::Z;
            let holes = w.facade.as_ref().map_or(&[][..], |f| f.openings.as_slice());
            let mut before = Assembly::default();
            let mut after = Assembly::default();
            wall(&mut before, &s, edge, holes, None, Surface::Paint);
            wall(&mut after, &s, edge, holes, None, Surface::Accent);
            let coverage = |a: &Assembly| {
                let mut fixed = Vec::new();
                let mut area = [0f32; 2];
                for ((mat, label), g) in &a.parts {
                    for t in g.indices.as_chunks::<3>().0 {
                        let tri = t.map(|i| bevy::math::Vec3::from_array(g.positions[i as usize]));
                        let n = bevy::math::Vec3::from_array(g.normals[t[0] as usize]);
                        let active = *mat == Surface::Accent;
                        if label == "wall"
                            && n.abs_diff_eq(z, 1e-5)
                            && tri
                                .iter()
                                .all(|p| (*p - tf.translation).dot(z).abs() < 2e-5)
                        {
                            area[usize::from(active)] +=
                                (tri[1] - tri[0]).cross(tri[2] - tri[0]).length() * 0.5;
                            for p in tri {
                                let local = tf.rotation.inverse() * (p - tf.translation);
                                assert!(
                                    !holes.iter().any(|o| local
                                        .truncate()
                                        .cmpgt(o.min + 2e-5)
                                        .all()
                                        && local.truncate().cmplt(o.max - 2e-5).all()),
                                    "paint vertex in opening {seed} {edge}"
                                );
                            }
                        } else {
                            assert!(!active, "paint on exterior or return {seed} {edge}");
                            fixed.push((*mat, label.clone(), tri, n));
                        }
                    }
                }
                (fixed, area)
            };
            let (old, plain) = coverage(&before);
            let (new, split) = coverage(&after);
            assert_eq!(old, new, "{seed} {edge}");
            assert!(split.iter().all(|&a| a > 0.8), "{seed} {edge}: {split:?}");
            assert!(
                (plain[0] - split[0] - split[1]).abs() < 0.00005 + plain[0] * 2e-6,
                "{seed} {edge}: {plain:?} vs {split:?}"
            );
            apertures += usize::from(!holes.is_empty());
            lined += usize::from(w.lining.is_some());
            sloped += usize::from(env.ceiling_drop.length() > 0.05);
            printed += usize::from(
                s.program.as_ref().unwrap().materials[Surface::Accent as usize]
                    .coating
                    .as_ref()
                    .unwrap()
                    .wall
                    .is_some(),
            );
            layouts.insert(format!("{:?}", s.layout));
        }
    }
    let divisions = counts[1..].iter().sum::<usize>();
    assert!(
        counts.iter().all(|&n| n >= 3) && counts[0] > 35 && divisions > 68,
        "{counts:?}"
    );
    assert!(
        apertures > 20
            && sloped > 15
            && lined > 4
            && printed > 30
            && printed < divisions
            && layouts.len() >= 17,
        "{apertures} {sloped} {lined} {printed} {layouts:?}"
    );
}
