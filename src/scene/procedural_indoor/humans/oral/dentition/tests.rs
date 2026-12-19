use super::*;
use crate::scene::procedural_indoor::envelope::ray_triangle;

struct Face {
    p: [Vec3; 3],
    min: Vec3,
    max: Vec3,
    tooth: usize,
}
impl Face {
    fn pierces(&self, other: &Self) -> bool {
        (0..3).any(|i| {
            let a = self.p[i];
            let d = self.p[(i + 1) % 3] - a;
            ray_triangle(a, d, other.p).is_some_and(|t| t < 1.)
        })
    }
}

// Check the actual polygons, including slanted sides, cutting edges and
// opposing teeth at maximum closure. Gum embeds the neck deliberately.
fn contacts(g: &Geometry, starts: [usize; 2]) -> Option<(usize, usize)> {
    let per_tooth = SECTION.len() * 4 + 1;
    let mut faces = Vec::with_capacity(1120);
    for &tri in g.indices.as_chunks::<3>().0 {
        let id = tri[0] as usize;
        let row = usize::from(id >= starts[1]);
        let i = (id - starts[row]) / per_tooth;
        if i >= 8 {
            continue;
        }
        let p = tri.map(|j| 1000. * Vec3::from(g.positions[j as usize]));
        let [a, b, c] = p;
        assert!((b - a).cross(c - a).length_squared() > 1e-9);
        faces.push(Face {
            p,
            min: a.min(b).min(c),
            max: a.max(b).max(c),
            tooth: 8 * row + i,
        });
    }
    faces.sort_unstable_by(|a, b| a.min.x.total_cmp(&b.min.x));
    for (i, f) in faces.iter().enumerate() {
        for other in &faces[i + 1..] {
            if other.min.x > f.max.x {
                break;
            }
            if f.tooth != other.tooth
                && other.min.cmple(f.max).all()
                && f.min.cmple(other.max).all()
                && (f.pierces(other) || other.pierces(f))
            {
                return Some((f.tooth, other.tooth));
            }
        }
    }
    None
}

#[test]
fn anterior_crowns_vary_without_crossing_their_neighbours_or_the_opposing_arch() {
    let mut previous_contacts = 0;
    let mut current_contacts = 0;
    let mut missing_contact = 0;
    let mut rise = Vec::new();
    let n = 1024;
    for seed in 0..n {
        let mut appearance = OralAppearance::sample(seed);
        if seed % 4 < 2 {
            appearance.overjet_m = 0.003;
            appearance.arch_depth = if seed % 2 == 0 { 0.84 } else { 1.12 };
        }
        let mouth = Mouth {
            origin: Vec3::ZERO,
            scale: 1.,
            appearance,
        };
        let mut previous = HumanAssembly::default();
        let mut current = HumanAssembly::default();
        let old = mouth.append(&mut previous, Mat4::IDENTITY, seed, false);
        let new = mouth.append(&mut current, Mat4::IDENTITY, seed, true);
        let a = &previous.parts[&HumanSurface::Lip];
        let b = &current.parts[&HumanSurface::Lip];
        assert_eq!(old, new);
        assert_eq!(a.indices, b.indices);
        assert_eq!(a.uvs, b.uvs);
        assert!(b.normals.iter().all(|n| Vec3::from(*n).is_normalized()));
        previous_contacts += u64::from(contacts(a, old).is_some());
        if let Some(pair) = contacts(b, new) {
            if current_contacts < 5 {
                eprintln!("contact seed {seed}, teeth {pair:?}, {appearance:?}");
            }
            current_contacts += 1;
        }
        let n = SECTION.len() * 4 + 1;
        let central = |side: usize| &b.positions[side * 4 * n..(side * 4 + 1) * n];
        let gap_mm: f32 = (0..2)
            .map(|side| {
                central(side)
                    .iter()
                    .map(|p| 1000. * p[0].abs())
                    .fold(f32::MAX, f32::min)
            })
            .sum();
        assert!((0.01..1.9).contains(&gap_mm), "{gap_mm} mm");
        missing_contact += u64::from(gap_mm > 0.48);
        rise.push(1000. * (b.positions[2 * n - 1][1] - b.positions[n - 1][1]));
    }
    rise.sort_unstable_by(f32::total_cmp);
    let range = [rise[0], rise[rise.len() / 2], *rise.last().unwrap()];
    println!("Teeth: {n} arch pairs, intersections before/after {previous_contacts}/{current_contacts}, midline spaces {missing_contact}, upper lateral incisor step (mm) {range:?}");
    assert_eq!(current_contacts, 0);
    assert!(missing_contact > 0 && missing_contact < n / 3);
    assert!(range[0] > 0.0 && range[2] < 1.4 && range[2] - range[0] > 0.7);
}
