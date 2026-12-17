//! Project the fitted forehead in head-local cylindrical coordinates. Counting
//! visible skin above the lowest strand catches loose locks appearing to grow
//! out of the face below the neighbouring hairline, even in a turned head.
use super::*;
use crate::scene::procedural_indoor::humans::hair::HairStyle;

const W: usize = 440;
const H: usize = 360;

fn uncovered_behind_forelock(person: &IndoorHuman) -> (usize, usize) {
    let head = build(person);
    let eyes = &head.parts[&HumanSurface::Eye].positions;
    let origin = eyes.iter().map(|&p| Vec3::from(p)).sum::<Vec3>() / eyes.len() as f32;
    let into = head.local_head_rotation.inverse();
    let scale = person.stature / 1.75;
    // Depth of skin, cut before the loose sections, and loose sections.
    let mut depth = vec![[0_f32; 3]; W * H];
    for surface in [HumanSurface::Skin, HumanSurface::Hair] {
        let mesh = &head.parts[&surface];
        let screen: Vec<_> = mesh
            .positions
            .iter()
            .map(|&p| {
                let q = into * (Vec3::from(p) - origin) / scale;
                // Sample 11 to 101 mm above the eyes in 0.25 mm increments.
                let back = 0.081 - q.z;
                Vec3::new(
                    q.x.atan2(back) * 210. + 0.5 * W as f32,
                    (q.y - 0.011) * 4000.,
                    back.hypot(q.x),
                )
            })
            .collect();
        for (index, tri) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
            let [a, b, c] = tri.map(|i| screen[i as usize]);
            let min = a.min(b).min(c);
            let max = a.max(b).max(c);
            let ab = b - a;
            let ac = c - a;
            let det = ab.truncate().perp_dot(ac.truncate());
            if det >= -1e-6 || max.x - min.x > W as f32 {
                continue; // Back-facing, degenerate or crossing the nape.
            }
            let layer = if surface == HumanSurface::Skin {
                0
            } else {
                1 + usize::from(index * 3 >= head.groom_binding.fall_indices.start)
            };
            let lo = min.truncate().ceil().max(Vec2::ZERO).as_ivec2();
            let hi = max
                .truncate()
                .floor()
                .min(Vec2::new(W as f32 - 1., H as f32 - 1.))
                .as_ivec2();
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let d = Vec2::new(x as f32, y as f32) - a.truncate();
                    let u = d.perp_dot(ac.truncate()) / det;
                    let v = ab.truncate().perp_dot(d) / det;
                    if u >= 0. && v >= 0. && u + v <= 1. {
                        let hit = &mut depth[y as usize * W + x as usize][layer];
                        *hit = hit.max(a.z + ab.z * u + ac.z * v);
                    }
                }
            }
        }
    }
    let mut total = 0;
    let mut worst = 0;
    for x in 0..W {
        let [mut edge, mut root] = [H; 2];
        let mut gap = 0;
        for (y, [skin, cut, loose]) in depth[x..].iter().copied().step_by(W).enumerate() {
            if cut > skin {
                root = y;
                break;
            }
            if loose > skin {
                edge = edge.min(y);
            } else if y > edge && skin > 0. {
                gap += 1;
            }
        }
        // Ignore the central part, the ends of long locks running below
        // this strip, and single-pixel antialiasing at the root.
        if x.abs_diff(W / 2) > 32 && edge > 5 && root > 60 && root > edge + 4 {
            total += gap;
            worst = worst.max(gap);
        }
    }
    (total, worst)
}

#[test]
fn front_sections_follow_the_individual_temple() {
    use crate::scene::procedural_indoor::layout::{IndoorLayout, IndoorManifest};
    let room =
        IndoorManifest::generate_with_humans(543, IndoorLayout::Coworking, 0.52, 0, 1.).unwrap();
    let bob = room.wearer(5_369_384_354_192_698_219);
    assert_eq!(
        HairStyle::from_id(bob.hairstyle),
        Some(HairStyle::AsymmetricBob)
    );
    let (_, worst) = uncovered_behind_forelock(bob);
    assert!(
        worst <= 16,
        "separated forelock on the turned bob at {worst} quarter-mm"
    );

    let mut gaps = [0; 2];
    let mut cuts = 0;
    for mut person in (0..300)
        .map(actor)
        .filter(IndoorHuman::has_forehead_roots)
        .take(64)
    {
        let style = HairStyle::from_id(person.hairstyle).unwrap();
        if !style.loose() || style == HairStyle::Locs {
            continue;
        }
        cuts += 1;
        gaps[1] += uncovered_behind_forelock(&person).0;
        person
            .appearance
            .as_mut()
            .unwrap()
            .face
            .portrait
            .as_mut()
            .unwrap()
            .detail = None;
        gaps[0] += uncovered_behind_forelock(&person).0;
    }
    println!("Exposed temple samples below the roots across {cuts} cuts: {gaps:?}");
    assert!(
        cuts >= 16 && gaps[1] * 10 < gaps[0] * 7,
        "{cuts} cuts {gaps:?}"
    );
}
