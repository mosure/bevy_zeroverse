use super::*;
use crate::scene::procedural_indoor::{
    envelope::ray_triangle,
    layout::{IndoorLayout, IndoorManifest},
    motion::IndoorMotionConfig,
    objects::{audit, build_object_at_version, kitchen::cabinet, part_label},
    validation::validate_layout,
};
use std::collections::{HashMap, HashSet};

/// Weld shading seams by exact position. A cut with sewn edges is one closed
/// genus-zero shell, including its two free hems and all of its return bends.
fn check_cut(g: &Geometry) {
    let mut edges = HashMap::new();
    let mut vertices = HashSet::new();
    for tri in g.indices.as_chunks::<3>().0 {
        let p = tri.map(|i| g.positions[i as usize].map(|v| if v == 0. { 0 } else { v.to_bits() }));
        vertices.extend(p);
        for (a, b) in [(p[0], p[1]), (p[1], p[2]), (p[2], p[0])] {
            assert_ne!(a, b);
            let v = edges.entry((a.min(b), a.max(b))).or_insert((0, 0));
            v.0 += 1;
            v.1 += if a < b { 1 } else { -1 };
        }
    }
    assert!(
        edges.values().all(|v| *v == (2, 0)),
        "open or multiply covered hem"
    );
    assert_eq!(vertices.len() + g.indices.len() / 3, edges.len() + 2);
}

#[test]
fn cuts_rest_inside_the_admitted_envelope_and_finish_is_independent() {
    let mut forms = [0; 4];
    let mut stocks = [0; 4];
    for seed in 0..256 {
        let mut o = audit::fixture(ObjectKind::KitchenTowel, seed);
        o.finish_seed = None;
        let mut rng = stream(seed, 4431);
        o.size = Vec3::new(
            rng.random_range(0.18..0.40),
            rng.random_range(0.018..0.07),
            rng.random_range(0.15..0.31),
        );
        dress_changing_towel(&mut o);
        let p = Towel::for_object(&o);
        let a = build_object_at_version(&o, None, VERSION);
        let r = audit::check(&o, &a).unwrap_or_else(|e| panic!("{p:?} {:?}: {e}", o.size));
        assert!(r.max_envelope_overrun_m < 0.00002);
        let (lo, hi) = a.bounds();
        assert!(lo.y.abs() < 1e-6 && (hi.y - o.size.y).abs() < 1e-6);
        let ((_, label), g) = a.parts.first_key_value().unwrap();
        assert_eq!(a.parts.len(), 1);
        assert_eq!(label, p.weave.towel_label());
        assert!(g.indices.len() / 3 <= 750);
        if seed < 24 {
            check_cut(g);
        }
        let k = match p.fold {
            Fold::Half => 0,
            Fold::Thirds => 1,
            Fold::Accordion => 2,
            Fold::Roll => 3,
        };
        if p.fold != Fold::Roll {
            // The returned hems may loft, but the broad faces should settle
            // together. A stack of independent suspended sheets fails this check.
            let crossings = hits(
                g,
                Vec3::new(0.013 * o.size.x, o.size.y + 0.04, 0.009 * o.size.z),
            );
            assert_eq!(crossings.len(), 2 * (k + 2), "{seed} {p:?}: {crossings:?}");
            for i in (1..crossings.len() - 1).step_by(2) {
                assert!(
                    crossings[i + 1] - crossings[i] < 0.0045,
                    "{seed} {p:?}: {crossings:?}"
                );
            }
        }
        forms[k] += 1;
        stocks[p.weave as usize] += 1;
        assert_eq!(installed_weave(&o, VERSION - 1), None);
        assert_eq!(installed_weave(&o, VERSION), Some(p.weave));
        o.finish_seed = Some(seed + 99);
        let other = build_object_at_version(&o, None, VERSION);
        let recolored = other.parts.values().next().unwrap();
        assert_eq!(g.positions, recolored.positions);
        assert_eq!(g.uvs, recolored.uvs);
    }
    assert!(forms.iter().all(|n| *n > 12) && stocks.iter().all(|n| *n > 12));
    println!(
        "256 product seeds, half/thirds/accordion/roll {forms:?}, four weave counts {stocks:?}"
    );
}

#[test]
fn hem_pattern_continues_from_the_skin_along_the_cut() {
    let mut g = Geometry::default();
    let rows =
        [0., 0.16, 0.27].map(|z| [-0.21, 0.015, 0.16].map(|x| Vec3::new(x, 0.08 * z, z + 0.13)));
    sheet::cut(&mut g, &rows, 0.002);
    let skins = 2 * rows.len() * rows[0].len();
    for i in skins..g.positions.len() {
        let same = g.positions[..skins]
            .iter()
            .position(|&p| p == g.positions[i])
            .unwrap();
        let delta = Vec2::from_array(g.uvs[same]) - Vec2::from_array(g.uvs[i]);
        if same % 2 == 0 {
            assert_eq!(delta, Vec2::ZERO);
        } else {
            assert!((delta.length() - 0.002).abs() < 1e-6);
        }
    }
}

fn hits(g: &Geometry, eye: Vec3) -> Vec<f32> {
    let mut hits: Vec<_> = g
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .filter_map(|ids| {
            let t = ids.map(|i| Vec3::from_array(g.positions[i as usize]));
            ray_triangle(eye, Vec3::NEG_Y, t).map(|v| eye.y - v)
        })
        .collect();
    hits.sort_by(f32::total_cmp);
    hits.dedup_by(|a, b| (*a - *b).abs() < 0.00001);
    hits
}

#[test]
fn drawer_cloth_bears_on_the_bar_and_travels_with_the_pull() {
    let mut checked = 0;
    let policy = IndoorMotionConfig {
        cabinet_fraction: 1.,
        ..default()
    };
    for seed in 0..1024 {
        let o = audit::fixture(ObjectKind::KitchenCounter, seed);
        let p = parameters(&o);
        if !has_drying_towel(&o, &p) {
            continue;
        }
        let pitch = cabinet::drawer_pitch(&o, &p);
        let drape = Drape::sample(&o, &p, pitch);
        let a = build_object_at_version(&o, Some(&policy), VERSION);
        let joint = a
            .joints
            .iter()
            .find(|j| j.parts.iter().any(|(_, l)| part_label(l) == "towel"))
            .unwrap();
        assert!(
            joint.translation.z > 0.
                && joint
                    .parts
                    .iter()
                    .any(|(_, s)| part_label(s) == "cabinet_hardware")
        );
        let cloth = |name| {
            &a.parts[joint
                .parts
                .iter()
                .find(|(_, l)| part_label(l) == name)
                .unwrap()]
        };
        let towel = cloth("towel");
        let hardware = cloth("cabinet_hardware");
        let (d, z) = body(&o, &p);
        let toe = (o.size.y * 0.08).min(0.11);
        let pull = cabinet::fronts::top_pull(Vec2::new(o.size.x - 0.026, pitch - 0.006), &p);
        let bar = Vec3::new(
            pull.x,
            toe + pitch * (p.shelves as f32 - 0.5) + pull.y,
            z + d * 0.5 + 0.014 + 0.036,
        );
        assert!(towel
            .positions
            .iter()
            .all(|v| v[2] > z + d * 0.5 + 0.026 && v[2] <= o.size.z * 0.5));
        assert!(towel.positions.iter().filter(|v| v[1] >= bar.y).all(
            |v| (v[0] - bar.x).abs() < cabinet::bar_half_span(p.handles) - cabinet::PULL_RADIUS
        ));
        for u in [-0.31, 0.01, 0.37] {
            let eye = bar + Vec3::new(drape.gather_x_m + u * drape.contact_width_m, 0.035, 0.00013);
            let cloth = hits(towel, eye);
            let hw = hits(hardware, eye);
            assert_eq!(cloth.len(), 2);
            let gap = cloth[0] - hw.last().unwrap();
            assert!(
                (-0.00002..0.001).contains(&gap),
                "seed {seed}, clearance {gap}"
            );
            let hw_y = *hw.last().unwrap();
            let crown = Vec3::new(eye.x, cloth[0], eye.z);
            let bearing = Vec3::new(eye.x, hw_y, eye.z);
            for t in [0., 0.5, 1.] {
                let at = joint.transform(joint.amount(t));
                assert!(
                    (at.transform_point(crown)
                        .distance(at.transform_point(bearing))
                        - gap.abs())
                    .abs()
                        < 1e-6
                );
            }
            assert!((cloth[1] - cloth[0] - drape.ply_m).abs() < 0.00025);
        }
        if checked < 6 {
            check_cut(towel);
            let old = build_object_at_version(&o, None, VERSION - 1);
            let old_towel = old
                .parts
                .iter()
                .find(|((_, l), _)| part_label(l) == "towel")
                .unwrap()
                .1;
            assert!(hits(old_towel, bar + Vec3::Y * 0.035).is_empty());
            assert!(
                towel.indices.len() < old_towel.indices.len()
                    && towel.positions.len() < old_towel.positions.len()
            );
        }
        checked += 1;
    }
    assert!(checked > 25, "only {checked} qualifying fitted cabinets");
    println!("{checked} mounted towels, three measured crown contacts per pull");
}

#[test]
fn changing_bench_rolls_and_folds_pass_actual_room_placement() {
    let mut counts = [0; 4];
    let mut lockers = [0; 2];
    let mut mounted = 0;
    for layout in [
        IndoorLayout::LockerRoom,
        IndoorLayout::Kitchen,
        IndoorLayout::Kitchenette,
    ] {
        for seed in 2..34 {
            let r = IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, 0.).unwrap();
            validate_layout(&r).unwrap();
            for o in &r.objects {
                if o.kind == ObjectKind::KitchenTowel && !o.neighbor {
                    let v = r.objects.iter().find(|s| Some(s.id) == o.support).unwrap();
                    let bench = v.kind == ObjectKind::Bench;
                    let roll = Towel::for_object(o).fold == Fold::Roll;
                    if v.kind == ObjectKind::Locker {
                        lockers[usize::from(roll)] += 1;
                        assert_eq!(
                            r.support_plane(o),
                            Some(crate::scene::procedural_indoor::layout::SupportPlane::LowerShelf)
                        );
                        if roll {
                            assert!((0.083..=0.144).contains(&o.size.z));
                        }
                        continue;
                    }
                    counts[if bench {
                        usize::from(roll)
                    } else {
                        2 + usize::from(roll)
                    }] += 1;
                    if bench {
                        assert!((o.position.y - v.position.y - v.size.y).abs() < 0.0005);
                        assert!(o.size.x < v.size.x * 0.55 && o.size.z < v.size.z);
                    }
                    if roll {
                        assert!(bench && (0.083..=0.144).contains(&o.size.z));
                    }
                } else if o.kind == ObjectKind::KitchenCounter
                    && has_drying_towel(o, &parameters(o))
                {
                    mounted += 1;
                }
            }
        }
    }
    println!(
        "96 furnished rooms, bench folded/rolled, other folded/rolled {counts:?}, lockers {lockers:?}, mounted {mounted}"
    );
    assert!(lockers.into_iter().all(|count| count > 0));
    assert!(counts[0] > 4 && counts[1] > 4 && counts[2] > 0 && counts[3] == 0 && mounted > 3);
}

#[test]
#[ignore = "bounded CPU mesh timing"]
fn compare_towel_construction_cost() {
    use std::{hint::black_box, time::Instant};
    let loose: Vec<_> = (0..128)
        .map(|s| audit::fixture(ObjectKind::KitchenTowel, s))
        .collect();
    let mounted: Vec<_> = (0..128)
        .map(|s| audit::fixture(ObjectKind::KitchenCounter, s))
        .filter(|o| has_drying_towel(o, &parameters(o)))
        .collect();
    for (name, items) in [("loose", loose), ("fitted cabinet", mounted)] {
        let mut times = [Vec::new(), Vec::new()];
        for repeat in 0..9 {
            for arm in if repeat % 2 == 0 { [0, 1] } else { [1, 0] } {
                let start = Instant::now();
                for _ in 0..5 {
                    for o in &items {
                        black_box(build_object_at_version(o, None, VERSION - 1 + arm as u32));
                    }
                }
                let us = start.elapsed().as_secs_f64() * 1e6 / (items.len() * 5) as f64;
                if repeat > 0 {
                    times[arm].push(us);
                }
            }
        }
        for v in &mut times {
            v.sort_by(f64::total_cmp);
        }
        println!(
            "{name} mesh microseconds per object: v380 {:.2}, v381 {:.2}",
            times[0][4], times[1][4]
        );
    }
}

#[test]
fn towels_keep_folded_dimensions_with_independently_registered_prints() {
    let mut directions = [0; 2];
    let mut origins = HashSet::new();
    for seed in 0..64 {
        let mut o = audit::fixture(ObjectKind::KitchenTowel, seed);
        o.finish_seed = Some(33452);
        o.size = Vec3::new(0.30, 0.048, 0.22);
        let mesh = |o: &IndoorObject, v| {
            build_object_at_version(o, None, v)
                .parts
                .into_values()
                .next()
                .unwrap()
        };
        let old = mesh(&o, LinenWeave::DYE_VERSION - 1);
        let new = mesh(&o, LinenWeave::DYE_VERSION);
        assert_eq!(old.positions, new.positions);
        assert_eq!(old.indices, new.indices);
        assert_eq!(old.normals, new.normals);
        assert_eq!(old.uvs.len(), new.uvs.len());
        let uv = |g: &Geometry, i: usize| Vec2::from_array(g.uvs[i]);
        // Estimate the cut from its longest baseline. Inferring a small
        // angle with acos on a short fold loses precision at the far hem.
        let distance = |i| uv(&old, 0).distance_squared(uv(&old, i));
        let wide = (1..old.uvs.len())
            .max_by(|&i, &j| distance(i).total_cmp(&distance(j)))
            .unwrap();
        assert!(distance(wide) > 0.08 * 0.08);
        let a = uv(&old, wide) - uv(&old, 0);
        let b = uv(&new, wide) - uv(&new, 0);
        let warp = Vec2::new(a.dot(b), a.perp_dot(b)).normalize();
        let angle = warp.y.atan2(warp.x);
        let quarter = angle > 1.;
        assert!((angle - if quarter { PI * 0.5 } else { 0. }).abs() < 0.022);
        directions[quarter as usize] += 1;
        let origin = uv(&new, 0) - warp.rotate(uv(&old, 0));
        assert!(origins.insert((origin * 1e4).as_ivec2()));
        for i in 0..old.uvs.len() {
            assert!((origin + warp.rotate(uv(&old, i))).distance(uv(&new, i)) < 0.000002);
        }
        o.finish_seed = Some(102);
        assert_eq!(new.uvs, mesh(&o, LinenWeave::DYE_VERSION).uvs);
    }
    assert!(directions.into_iter().all(|n| n >= 7));
}
