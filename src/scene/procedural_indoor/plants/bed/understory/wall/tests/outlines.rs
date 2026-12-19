//! Compare front elevations of the installed meshes. Changing finish names,
//! the wall or the camera cannot explain a change here.
use super::*;

const WIDTH: u32 = 72;
const HEIGHT: usize = 40;
type Mask = [u128; HEIGHT];

fn silhouette(o: &IndoorObject, a: &Assembly) -> Mask {
    let mut m = [0; HEIGHT];
    let scale = Vec2::new(WIDTH as f32, HEIGHT as f32) / o.size.xy();
    for g in a.parts.values() {
        for face in g.indices.as_chunks::<3>().0 {
            let [a, b, c] = face.map(|i| {
                let p = Vec3::from_array(g.positions[i as usize]);
                (p.xy() + Vec2::X * o.size.x * 0.5) * scale
            });
            let y0 = a.y.min(b.y).min(c.y).max(0.) as usize;
            let y1 = a.y.max(b.y).max(c.y).ceil() as usize;
            for (j, row) in m.iter_mut().enumerate().take(y1).skip(y0) {
                let y = j as f32 + 0.5;
                let mut lo = WIDTH as f32;
                let mut hi = 0_f32;
                for (p, q) in [(a, b), (b, c), (c, a)] {
                    if (p.y > y) != (q.y > y) {
                        let x = p.x + (q.x - p.x) * (y - p.y) / (q.y - p.y);
                        lo = lo.min(x);
                        hi = hi.max(x);
                    }
                }
                let l = (lo + 0.5) as u32;
                let h = (hi + 0.5) as u32;
                if h > l {
                    *row |= (1u128 << h) - (1u128 << l);
                }
            }
        }
    }
    m
}

fn difference(a: &Mask, b: &Mask) -> f32 {
    let mut either = 0;
    let mut changed = 0;
    for (&x, &y) in a.iter().zip(b) {
        either += (x | y).count_ones();
        changed += (x ^ y).count_ones();
    }
    changed as f32 / either as f32
}

#[test]
fn garden_structure_changes_across_seeds_even_when_the_dimensions_are_fixed() {
    let mut counts = std::collections::BTreeMap::new();
    let mut masks = Vec::new();
    let mut fill = Vec::new();
    let mut open = 0;
    for seed in 0..192 {
        let mut o = fixture(seed);
        o.size = Vec3::new(2.73, 1.56, 0.346);
        let garden = WallGarden::sample(&o).unwrap();
        if garden.collection == Collection::DryGarden {
            assert_ne!(garden.style, Style::Cascade);
        }
        *counts.entry(garden.style).or_insert(0) += 1;
        let mut a = Assembly::default();
        garden.build(&mut a, &o);
        let mask = silhouette(&o, &a);
        let covered = mask.iter().map(|row| row.count_ones()).sum::<u32>() as f32
            / (WIDTH as usize * HEIGHT) as f32;
        let solid_rows = mask
            .iter()
            .filter(|&&row| row.count_ones() * 5 > WIDTH * 4)
            .count();
        fill.push(covered);
        open += usize::from(solid_rows == 0);
        masks.push(mask);
    }
    fill.sort_unstable_by(f32::total_cmp);
    let mut delta = Vec::new();
    for (i, m) in masks.iter().enumerate() {
        delta.extend(masks[..i].iter().map(|n| difference(m, n)));
    }
    delta.sort_unstable_by(f32::total_cmp);
    let median = delta[delta.len() / 2];
    eprintln!("192 equal walls {counts:?}, cover p10/50/90 {:.3}/{:.3}/{:.3}, {open} without full bands, median pairwise dissimilarity {median:.3}",fill[19],fill[96],fill[172]);
    assert_eq!(counts.len(), 5);
    assert!(counts.values().all(|&n| (8..80).contains(&n)));
    let close = delta.partition_point(|&d| d < 0.25);
    assert!(fill[19] < 0.27 && fill[172] > 0.55 && fill[172] - fill[19] > 0.38);
    assert!(open > 40 && median > 0.70 && 100 * close < delta.len());
}
