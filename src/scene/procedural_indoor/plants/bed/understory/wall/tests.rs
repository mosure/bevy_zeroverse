use super::*;
use crate::scene::procedural_indoor::{materials, objects::audit};
mod outlines;

pub(super) fn fixture(seed: u64) -> IndoorObject {
    let mut r = stream(seed, 0x636c696d62);
    let mut o = audit::fixture(ObjectKind::PlantingBed, seed);
    o.variant = variant(Collection::sample(&mut r));
    o.size = Vec3::new(
        r.random_range(1.42..4.45),
        r.random_range(0.94..2.46),
        r.random_range(0.275..0.427),
    );
    o.solid = false;
    o
}

#[test]
fn hanging_roots_touch_actual_soil_and_rails_support_every_row() {
    use crate::scene::procedural_indoor::plants::bed::tests::heights;
    let mut cascades = 0;
    let mut split = 0;
    let mut stepped = 0;
    let mut crops = std::collections::BTreeSet::new();
    for seed in 0..256 {
        let o = fixture(seed);
        let collection = stock(&o).unwrap();
        let bed = Trays::sample(&o, collection, false);
        crops.insert((collection as u8, bed.rows.len(), bed.finish));
        if bed.rows[0].min_m.x != bed.rows[1].min_m.x {
            stepped += 1;
        }
        let mut a = Assembly::default();
        bed.build(&mut a, &o);
        let soil = a
            .parts
            .iter()
            .find(|((s, _), _)| *s == Surface::Soil)
            .unwrap()
            .1;
        if bed.rows.iter().any(|row| row.min_m.x > 0.) {
            split += 1;
        }
        for (slot, row) in bed.rows.iter().enumerate() {
            let mut supports = 0;
            for other in &bed.rows[..slot] {
                assert!(!row.min_m.cmplt(other.max_m).all() || !row.max_m.cmpgt(other.min_m).all());
            }
            bed.rails(&o, |c, size| {
                let (lo, hi) = (c - size * 0.5, c + size * 0.5);
                assert!((lo.z + o.size.z * 0.5).abs() < 1e-5);
                if lo.x >= row.max_m.x || hi.x <= row.min_m.x {
                    return;
                }
                supports += 1;
                assert!(lo.x > row.min_m.x + bed.lip_m && hi.x < row.max_m.x - bed.lip_m);
                assert!(hi.z > row.min_m.z && hi.y > row.min_m.y && lo.y < row.max_m.y);
            });
            assert!(supports >= 2);
            for p in &row.plants {
                let q = p.cluster.root;
                assert!(
                    q.x > row.min_m.x + bed.lip_m
                        && q.x < row.max_m.x - bed.lip_m
                        && q.z > row.min_m.z + bed.lip_m
                        && q.z < row.max_m.z - bed.lip_m
                );
                assert!(heights(soil, q.xz()).any(|y| (y - q.y).abs() < 1e-5));
                if p.trail_m > 0. {
                    assert!(q.y - p.trail_m > 0.);
                    assert_ne!(collection, Collection::DryGarden);
                    cascades += 1;
                }
            }
        }
        assert_eq!(soil.indices.len(), 6 * bed.rows.len());
    }
    eprintln!(
        "256 gardens, {stepped} stepped, {split} split, {cascades} runners, {} combinations",
        crops.len()
    );
    assert!(split > 33 && split < 132);
    assert!(stepped > 48 && stepped < 180 && cascades > 200 && crops.len() > 30);
}

#[test]
fn living_wall_mesh_and_visibility_fit_the_installed_envelope() {
    let mut sum = 0;
    let mut peak = 0;
    for seed in 0..128 {
        let o = fixture(seed);
        let mut solid = Vec::new();
        assert!(crate::scene::procedural_indoor::plants::bed::sight_boxes(
            &o,
            bevy_zeroverse_capture::GENERATOR_VERSION,
            |c, h| solid.push((c, h))
        ));
        let mut a = Assembly::default();
        crate::scene::procedural_indoor::plants::bed::build(
            &mut a,
            &o,
            bevy_zeroverse_capture::GENERATOR_VERSION,
        );
        let mut triangles = 0;
        for ((s, label), g) in &a.parts {
            if let Some(i) = materials::finish_slot(*s, label) {
                assert!(materials::registered_finish(*s, i));
            }
            for p in &g.positions {
                let v = Vec3::from_array(*p);
                assert!(
                    (v - o.size * Vec3::Y * 0.5)
                        .abs()
                        .cmple(o.size * 0.5 + Vec3::splat(1e-5))
                        .all(),
                    "{seed} {s:?} {v} outside {:?}",
                    o.size
                );
                assert!(
                    solid
                        .iter()
                        .any(|(c, h)| (v - *c).abs().cmple(*h + Vec3::splat(1e-5)).all()),
                    "{seed} {s:?} {v} escapes sight proxy"
                );
            }
            triangles += g.indices.len() / 3;
            for t in g.indices.as_chunks::<3>().0 {
                let [a, b, c] = t.map(|i| Vec3::from_array(g.positions[i as usize]));
                let n = (b - a).cross(c - a).normalize();
                assert!(
                    t.iter()
                        .all(|i| n.dot(Vec3::from_array(g.normals[*i as usize])) > 0.),
                    "{seed} {s:?} {t:?} {a} {b} {c}"
                );
            }
        }
        sum += triangles;
        peak = peak.max(triangles);
    }
    eprintln!("128 wall gardens average {} tris, max {peak}", sum / 128);
    assert!(sum / 128 < 4300 && peak < 9100);
}
