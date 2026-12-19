//! Strelitzia grows in fans, with successive leaves emerging to alternating
//! sides. Older stalks open outward. A second shoot can establish another rank
//! at a different angle without turning the plant into a radial rosette.
use super::*;
use crate::scene::procedural_indoor::geometry::Geometry;

#[derive(serde::Serialize)]
pub(crate) struct PaddleFan {
    pub(super) blades: usize,
    pub(super) main_blades: usize,
    secondary_angle: f32,
    clockwise: bool,
    rank_spread: f32,
    basal_pitch: f32,
    tip_pitch: f32,
    breadth: f32,
    weathering: f32,
    pub(super) unfurling: bool,
}

impl PaddleFan {
    pub(crate) fn sample(seed: u64, growth: &Growth) -> Self {
        let mut habit = stream(seed, u64::from_le_bytes(*b"Strelitz"));
        let dual = habit.random::<f32>() < 0.32 + 0.56 * growth.maturity;
        let blades = growth.count(if dual {
            habit.random_range(9..=13)
        } else {
            habit.random_range(6..=10)
        });
        let side = if dual {
            habit.random_range(3..=(blades / 2).min(5))
        } else {
            0
        };
        Self {
            blades,
            main_blades: blades - side,
            secondary_angle: habit.random_range(1.18..1.98),
            clockwise: habit.random(),
            rank_spread: habit.random_range(0.24..0.63),
            basal_pitch: habit.random_range(-0.085..0.59),
            tip_pitch: habit.random_range(1.38..1.56),
            breadth: habit.random_range(0.21..0.28) * growth.leaf_aspect,
            weathering: habit.random_range(0.04..0.85),
            unfurling: habit.random_bool(0.48),
        }
    }

    pub(super) fn build(&self, a: &mut Assembly, seed: u64, growth: &Growth, space: Canopy) {
        let mut r = stream(seed, u64::from_le_bytes(*b"PetioleS"));
        let height = space.clearance();
        let radius = space.radius;
        let cross = radial(growth.shoot_phase).cross(Vec3::Y);
        let turn = if self.clockwise { 1. } else { -1. };
        let paired = self.blades != self.main_blades;
        // A basal offset grows below the main fan. Put it across the
        // taller leaves so its stalks have space between the two ranks.
        let companion = r.random_range(0.46..0.72);
        for j in 0..self.blades {
            let (i, count, span, axis, centre) = if j < self.main_blades {
                (
                    j,
                    self.main_blades,
                    height,
                    growth.shoot_phase,
                    if paired { -0.18 } else { 0. },
                )
            } else {
                (
                    j - self.main_blades,
                    self.blades - self.main_blades,
                    height * companion,
                    growth.shoot_phase + turn * self.secondary_angle,
                    0.45,
                )
            };
            let youth = growth
                .node(i, count - 1)
                .lerp(i as f32 / (count - 1) as f32, 0.56);
            let side = if i.is_multiple_of(2) { turn } else { -turn };
            let splay = (0.5 - youth) * self.rank_spread * if paired { 0.85 } else { 1.86 };
            let heading = axis + splay + r.random_range(-0.15..0.15);
            let direction = radial(heading) * side;
            let root = space.base
                + (cross * centre + direction * (0.07 + 0.22 * (1. - youth))) * space.roots;
            let young = self.unfurling && i + 1 == count;
            let reach = radius * (r.random_range(0.32..0.41) - 0.22 * youth);
            let pitch = self.basal_pitch.lerp(self.tip_pitch, youth) + r.random_range(-0.06..0.06);
            let length =
                (span * r.random_range(0.43..0.56)).min(radius * r.random_range(1.47..2.26));
            let high = span * r.random_range(0.94..0.985) - pitch.sin() * length;
            let low = span * r.random_range(0.19..0.26);
            let level = space.rim + low.lerp(high, youth);
            let joint = (root * 0.29).with_y(level) + direction * reach;
            let knee = root.lerp(joint, 0.51) - direction * (reach * 0.33);
            let thickness = (span * 0.015).min(radius * 0.058).min(space.roots * 0.115);
            a.part(Surface::Succulent, "other_prop").tapered_tube(
                &[root, knee, joint],
                thickness,
                thickness * 0.32,
                6,
            );
            let width =
                (length * self.breadth * r.random_range(0.89..1.13) * (1. - 0.22 * youth.powi(4)))
                    .min(radius * 0.48)
                    * if young {
                        r.random_range(0.32..0.63)
                    } else {
                        1.
                    };
            let leaf = Paddle {
                direction: radial(heading + r.random_range(-0.19..0.19)) * side,
                pitch,
                length,
                width,
                arch: r.random_range(0.055..0.12) * (1. - 0.69 * youth),
                fall: (1. - youth) * growth.droop * 0.44,
                roll: r.random_range(-0.38..0.38),
                cup: if young { 0.73 } else { growth.leaf_curl },
                tear: (r.random::<f32>() < self.weathering * (1. - youth)).then(|| {
                    (
                        r.random_range(3..=7),
                        r.random::<bool>(),
                        r.random_range(0.14..0.54),
                    )
                }),
            };
            let surface = if young || r.random::<f32>() < 0.06 + 0.26 * youth * youth {
                Surface::LeafLight
            } else {
                Surface::Leaf
            };
            space.blade(a.part(surface, "other_prop"), joint, |g| {
                leaf.append(g, growth.veins.batch(surface))
            });
        }
    }
}

struct Paddle {
    direction: Vec3,
    pitch: f32,
    length: f32,
    width: f32,
    arch: f32,
    fall: f32,
    roll: f32,
    cup: f32,
    tear: Option<(usize, bool, f32)>,
}

impl Paddle {
    fn append(&self, g: &mut Geometry, veins: venation::Atlas) {
        let (s, c) = self.pitch.sin_cos();
        let axis = self.direction * c + Vec3::Y * s;
        let lateral = self.direction.cross(Vec3::Y);
        let up = lateral.cross(axis);
        let center = |t: f32| {
            let bend = 4. * self.arch * t * (1. - t) - self.fall * t.powi(4);
            (axis * t + up * bend) * self.length
        };
        let mut positions = [Vec3::ZERO; 29];
        let mut uvs = [[0.5, 0.]; 29];
        for row in 1_usize..10 {
            let mut t = row as f32 / 10.;
            if let Some((cut, _, _)) = self.tear {
                // Move the adjacent sections up to the split to open a thin
                // physical notch. The midrib and opposite side stay intact.
                if row.abs_diff(cut) == 1 {
                    t = (cut as f32 * 0.1).lerp(t, 0.21);
                }
            }
            let envelope = (4. * t * (1. - t)).sqrt() * (0.82 + 0.28 * t);
            let rib = center(t);
            let index = row * 3 - 1;
            positions[index] = rib;
            uvs[index] = [0.5, t];
            for (right, slot, sign) in [(false, index - 1, -1.), (true, index + 1, 1.)] {
                let margin = match self.tear {
                    Some((station, side, extent)) if row == station && side == right => extent,
                    _ => 1.,
                };
                let q = sign * envelope * margin;
                let roll = self.roll * (t - 0.2);
                let cup = self.cup * (1. - 1.46 * t);
                positions[slot] =
                    rib + (lateral * q + up * (q * roll + q.abs() * cup)) * self.width;
                uvs[slot] = [0.5 + 0.5 * q, t];
            }
        }
        positions[28] = center(1.);
        uvs[28] = [0.5, 1.];
        veins.strip::<_, 108>(g, positions, uvs);
    }
}
