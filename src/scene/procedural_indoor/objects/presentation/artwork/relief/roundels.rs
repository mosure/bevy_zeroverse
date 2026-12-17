//! Mixed-media wall hangings. Each disc has a flat back or mounting ring
//! and an individual glazed or turned face. Gaps expose the real wall.
use super::*;
use crate::scene::procedural_indoor::materials::{polymer, variants};

#[derive(Clone, Copy, Debug, serde::Serialize)]
enum Profile {
    Bowl,
    Ring,
    Boss,
}

#[derive(Clone, Debug, serde::Serialize)]
struct Plate {
    at: Vec2,
    radius: f32,
    depth: f32,
    profile: Profile,
    rim: f32,
    finish: usize,
}

#[derive(Clone, Debug, serde::Serialize)]
pub(super) struct Arrangement {
    plates: Vec<Plate>,
    palette: [(Surface, Option<usize>); 3],
}
impl Arrangement {
    pub(super) fn sample(o: &IndoorObject) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"Medallio"));
        let vertical = o.size.y > o.size.x;
        let dims = if vertical { o.size.yx() } else { o.size.xy() };
        let count = (dims.x / (dims.y * r.random_range(0.46..0.84)).min(1.01))
            .round()
            .clamp(1., 9.) as usize;
        let pitch = dims.x / count as f32;
        let mut centers = Vec::with_capacity(16);
        let gap = r.random_range(0.016..0.063_f32).min(pitch * 0.2);
        let sweep = r.random_range(-0.19..0.19);
        let arc = r.random_range(-0.18..0.18);
        let shared = r.random_bool(0.34);
        let scale = r.random_range(0.32..0.43);
        for i in 0..count {
            let u = (i as f32 + 0.5) / count as f32;
            let k = if shared {
                scale
            } else {
                r.random_range(0.23..0.46)
            };
            let radius = (pitch - gap).min(dims.y).min(1.12) * k;
            let jitter = if shared {
                0.
            } else {
                r.random_range(-0.16..0.16)
            };
            let height = (0.5 + sweep * (u - 0.5) + arc * (PI * u).sin() + jitter) * dims.y;
            centers.push((
                Vec2::new(u * dims.x, height.clamp(radius, dims.y - radius)),
                radius,
            ));
        }
        // Fill some of the negative space with successively smaller works.
        // Bound the candidate count even for long, narrow commissions.
        let target = r.random_range(count + 1..=16);
        for i in 0..72 {
            if centers.len() >= target {
                break;
            }
            let point = Vec2::new(r.random(), r.random()) * dims;
            let limit = point.min(dims - point).min_element();
            if limit < 0.062 {
                continue;
            }
            let desired = 0.072 + 0.28 * (1. - i as f32 / 72.);
            let mut radius = desired.min(limit);
            for &(other, size) in &centers {
                radius = radius.min(point.distance(other) - size - gap);
                if radius < 0.062 {
                    break;
                }
            }
            if radius >= 0.062 {
                centers.push((point, radius));
            }
        }
        let family = match r.random_range(0..3) {
            0 => Profile::Bowl,
            1 => Profile::Boss,
            _ => Profile::Ring,
        };
        let plates = centers
            .into_iter()
            .map(|(pos, radius)| {
                let at = if vertical { pos.yx() } else { pos };
                let profile = if r.random_bool(0.66) {
                    family
                } else if r.random_bool(0.45) {
                    Profile::Ring
                } else {
                    Profile::Bowl
                };
                Plate {
                    at: at - Vec2::X * o.size.x * 0.5,
                    radius,
                    profile,
                    depth: o.size.z.min(radius * 0.46) * r.random_range(0.62..0.99),
                    rim: r.random_range(0.32..0.68),
                    finish: r.random_range(0..3),
                }
            })
            .collect();
        let mut colors = stream(o.seed, u64::from_le_bytes(*b"WallClay"));
        let stock = match colors.random_range(0..5) {
            0 => [Surface::Wood, Surface::Metal, Surface::Wood],
            1 => [Surface::Ceramic, Surface::Terracotta, Surface::Ceramic],
            2 => [Surface::Metal, Surface::Ceramic, Surface::Wood],
            3 => [Surface::Wood, Surface::Plastic, Surface::Plastic],
            _ => [Surface::Ceramic, Surface::Plastic, Surface::Terracotta],
        };
        let palette = stock.map(|s| {
            let slot = if s == Surface::Plastic {
                polymer::product_slot(Surface::Accent, colors.random())
            } else {
                variants::supports(s).then(|| variants::slot(colors.random()))
            };
            (s, slot)
        });
        Self { plates, palette }
    }

    pub(super) fn build(&self, a: &mut Assembly, o: &IndoorObject) {
        let labels = self.palette.map(|(_, slot)| {
            slot.map_or_else(|| "picture".to_owned(), |n| format!("picture#finish{n}"))
        });
        for d in &self.plates {
            let (surface, _) = self.palette[d.finish];
            let g = a.part(surface, &labels[d.finish]);
            let tf = Transform::from_translation(d.at.extend(-0.5 * o.size.z))
                .with_rotation(Quat::from_rotation_x(FRAC_PI_2));
            let rim = d.rim;
            let profile = match d.profile {
                Profile::Bowl => [
                    (0., 0.),
                    (0.63, 0.),
                    (0.75, 0.33),
                    (1., 0.88),
                    (0.95, 1.),
                    (rim, 0.43),
                    (0., 0.43),
                ],
                Profile::Ring => [
                    (rim, 0.),
                    (0.925, 0.),
                    (1., 0.54),
                    (0.96, 0.97),
                    (0.93, 1.),
                    (rim, 0.73),
                    (rim, 0.),
                ],
                Profile::Boss => [
                    (0., 0.),
                    (0.86, 0.),
                    (1., 0.23),
                    (1., 0.52),
                    (0.91, 0.72),
                    (rim * 0.7, 1.),
                    (0., 1.),
                ],
            };
            g.lathe(
                &profile.map(|(r, h)| (r * d.radius, h * d.depth)),
                if d.radius > 0.23 {
                    32
                } else if d.radius > 0.135 {
                    24
                } else {
                    16
                },
                tf,
            );
        }
    }
}
#[cfg(test)]
#[test]
fn separate_turned_pieces_have_air_gaps_mount_flat_and_stay_inside_the_reserved_bay() {
    use crate::scene::procedural_indoor::objects::{audit, build_object, part_label};
    let mut families = [0; 3];
    let mut counts = std::collections::BTreeSet::new();
    let mut open = 0;
    for seed in 0..256 {
        let mut r = stream(seed, 193);
        let mut o = audit::fixture(ObjectKind::WallArt, seed);
        o.variant = ROUNDELS;
        o.size = Vec3::new(
            r.random_range(0.94..7.45),
            r.random_range(0.63..2.41),
            r.random_range(0.05..0.12),
        );
        let design = Arrangement::sample(&o);
        let a = build_object(&o);
        let stats = audit::check(&o, &a).unwrap();
        assert!(stats.triangles <= 16 * 32 * 12 && stats.batches <= 3);
        assert!(stats.max_envelope_overrun_m < 0.00001);
        assert_eq!(description(&o), serde_json::json!(design));
        counts.insert(design.plates.len());
        let mut area = 0.;
        for (i, d) in design.plates.iter().enumerate() {
            families[d.profile as usize] += 1;
            area += PI * d.radius * d.radius;
            assert!(d.depth > 0.007 && d.depth < o.size.z);
            for e in &design.plates[..i] {
                assert!(d.at.distance(e.at) > d.radius + e.radius + 0.015);
            }
            // Every isolated piece touches the rear mounting plane.
            assert!(a.parts.values().flat_map(|g| g.positions.iter()).any(|&p| {
                let p = Vec3::from_array(p);
                (p.z + o.size.z * 0.5).abs() < 1e-6 && p.xy().distance(d.at) < d.radius
            }));
        }
        open += usize::from(area < 0.55 * o.size.x * o.size.y);
        for ((_, tag), g) in &a.parts {
            assert_eq!(part_label(tag), "picture");
            for tri in g.indices.as_chunks::<3>().0 {
                let [x, y, z] = tri.map(|i| Vec3::from(g.positions[i as usize]));
                let n = (y - x).cross(z - x);
                assert!(tri
                    .iter()
                    .all(|&i| n.dot(Vec3::from(g.normals[i as usize])) > 0.));
            }
        }
    }
    assert!(families.iter().all(|&n| n > 160) && counts.len() > 10 && open > 160);
}
