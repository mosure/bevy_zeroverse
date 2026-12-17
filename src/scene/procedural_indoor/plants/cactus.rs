//! Fleshy, connected cactus shoots. The parent and all its branches occupy
//! one fitted nursery envelope, independently of the container or ground.
use super::*;
use crate::scene::procedural_indoor::geometry::{Geometry, ProfileJoints, RevolvedOutline};
#[cfg(test)]
mod tests;

pub(super) const VERSION: u32 = 498;
#[derive(Clone, Copy)]
enum Section {
    Ribbed {
        count: u32,
        depth: f32,
        fullness: f32,
    },
    Paddle {
        aspect: f32,
    },
}

#[derive(Clone, Copy)]
struct Shoot {
    root: Vec3,
    radius: f32,
    rise: f32,
    run: Vec3,
    angle: f32,
    elbow: f32,
    section: Section,
}

impl Shoot {
    /// A shear retains horizontal rings. The elbow takes most of its
    /// outward step shortly after it leaves the parent, then turns up.
    fn shift(self, t: f32) -> f32 {
        t * (1. + self.elbow * (1. - t))
    }
    fn axis(self, t: f32) -> Vec3 {
        self.root + self.run * self.shift(t) + Vec3::Y * (self.rise * t)
    }
    fn build(self, g: &mut Geometry) {
        let (outline, profile) = match self.section {
            Section::Ribbed {
                count,
                depth,
                fullness: f,
            } => (
                RevolvedOutline::round(4 * count, depth, count),
                [
                    (0., 0.),
                    (0.69 - 0.20 * f, 0.035),
                    (0.87 - 0.19 * f, 0.116),
                    (0.97 - 0.09 * f, 0.28),
                    (1., 0.57),
                    (0.96 - 0.06 * f, 0.81),
                    (0.85 - 0.14 * f, 0.93),
                    (0.60 - 0.17 * f, 0.981),
                    (0., 1.),
                ],
            ),
            Section::Paddle { aspect } => (
                RevolvedOutline::round(14, 0., 0).scaled(Vec2::new(1., aspect)),
                [
                    (0., 0.),
                    (0.30, 0.068),
                    (0.59, 0.21),
                    (0.84, 0.38),
                    (1., 0.62),
                    (0.95, 0.79),
                    (0.72, 0.92),
                    (0.42, 0.977),
                    (0., 1.),
                ],
            ),
        };
        let start = g.positions.len();
        let tf = Transform::from_translation(self.root)
            .with_rotation(Quat::from_rotation_y(-self.angle));
        // A root crosses the grade. Avoid a coplanar cut end sitting on soil.
        let mut section = profile.map(|(r, h)| (r * self.radius, h * self.rise));
        section[0].1 = -(0.027 * self.rise).min(0.004);
        outline.sweep(g, &section, ProfileJoints::Smooth, tf);
        let positions = &mut g.positions[start..];
        let normals = &mut g.normals[start..];
        for (p, n) in positions.iter_mut().zip(normals) {
            let t = (p[1] - self.root.y) / self.rise;
            let grad = self.run * ((1. + self.elbow * (1. - 2. * t)) / self.rise);
            *p = (Vec3::from_array(*p) + self.run * self.shift(t)).to_array();
            // Inverse transpose of the same displacement derivative.
            n[1] -= n[0] * grad.x + n[2] * grad.z;
            *n = Vec3::from_array(*n).normalize().to_array();
        }
    }
}

fn ribbed(o: &IndoorObject, growth: &Growth, s: Canopy, mut emit: impl FnMut(Shoot)) {
    let mut r = stream(o.seed, u64::from_le_bytes(*b"Cereus01"));
    let height = s.height * r.random_range(0.79..0.985);
    let width = s.roots.min(s.radius);
    let ribs = r.random_range(6..=13);
    let depth = r.random_range(0.085..0.24);
    let barrel = (2.4 * width / height).clamp(0., 1.) * r.random_range(0.60..1.);
    let radius = (width * r.random_range(0.43..0.69)).min(height * r.random_range(0.33..0.54));
    let axis = growth.shoot_phase;
    let center = Shoot {
        root: s.base,
        radius,
        rise: height,
        angle: axis,
        run: radial(axis) * r.random_range(0.025..0.19) * width.min(height),
        elbow: r.random_range(-0.45..0.6),
        section: Section::Ribbed {
            count: ribs,
            depth,
            fullness: barrel,
        },
    };
    emit(center);
    let branched = height > 4.2 * radius && r.random_bool(0.54);
    let count = if branched {
        r.random_range(1..=3)
    } else if r.random_bool(0.24) {
        0
    } else {
        r.random_range(2..=5)
    };
    for j in 0..count {
        let angle = axis + (j as f32 + 0.5) * TAU / count as f32 + r.random_range(-0.22..0.22);
        let dir = radial(angle);
        let t = if branched {
            r.random_range(0.24..0.56_f32)
                .max((s.rim - s.base.y + 0.03 * height) / height)
        } else {
            0.
        };
        if t > 0.66 {
            continue;
        }
        let (root, side_radius) = if branched {
            (center.axis(t), radius * r.random_range(0.47..0.73))
        } else {
            let sr = radius * r.random_range(0.32..0.54);
            (s.base + dir * (width - sr) * 0.78, sr)
        };
        let rise = (height * (1. - t))
            * if branched {
                r.random_range(0.54..0.96)
            } else {
                r.random_range(0.27..0.81)
            };
        let wanted = if branched {
            (radius + side_radius) * r.random_range(1.35..2.65)
        } else {
            (s.radius * 0.45).min(rise * 0.60) * r.random_range(0.42..0.98)
        };
        let mut travel = wanted
            .min(rise * 0.86)
            .min(s.reach(root, dir, side_radius) * 0.94);
        if !branched && s.rim > s.base.y {
            // This shoot sprouts in the pot. Do not drift out through
            // the wall before clearing the lip.
            let rim_t = ((s.rim - s.base.y) / rise).min(1.);
            travel = travel.min((width - side_radius - root.xz().length()).max(0.) / rim_t);
        }
        if branched && travel < radius + side_radius * 0.5 {
            continue;
        }
        emit(Shoot {
            root,
            radius: side_radius,
            rise,
            run: dir * travel,
            angle,
            elbow: if branched { 0.97 } else { 0. },
            section: Section::Ribbed {
                count: (ribs - 2).max(5),
                depth,
                fullness: barrel,
            },
        });
    }
}

/// Each pad begins inside the parent, even on a short plant.
fn pads(o: &IndoorObject, growth: &Growth, s: Canopy, mut emit: impl FnMut(Shoot)) {
    let mut r = stream(o.seed, u64::from_le_bytes(*b"Opuntias"));
    let height = s.height * r.random_range(0.79..0.98);
    let tiers = if height > 2.9 * s.radius {
        4
    } else if height > 1.7 * s.radius || r.random_bool(0.59) {
        3
    } else {
        2
    };
    let length = height / (1. + 0.8 * (tiers - 1) as f32);
    let aspect = r.random_range(0.23..0.45);
    let width = (length * r.random_range(0.28..0.47)).min(s.radius * 0.43);
    let mut parent = Shoot {
        root: s.base,
        radius: width.min(0.74 * s.roots),
        rise: length,
        run: radial(growth.shoot_phase) * s.roots * r.random_range(0.0..0.13),
        angle: growth.shoot_phase,
        elbow: 0.,
        section: Section::Paddle { aspect },
    };
    emit(parent);
    let ceiling = s.base.y + height;
    for level in 1..tiers {
        let base = parent;
        let angle = growth.angle(level);
        let count = if level == 1 {
            r.random_range(2..=3)
        } else {
            r.random_range(1..=2)
        };
        for j in 0..count {
            let root = base.axis(if j == 0 {
                0.80
            } else {
                r.random_range(0.56..0.80)
            });
            let yaw = angle + j as f32 * TAU / count as f32 + r.random_range(-0.31..0.31);
            let dir = radial(yaw);
            let rise = (ceiling - root.y).min(
                length
                    * if j == 0 {
                        1.
                    } else {
                        r.random_range(0.55..0.95)
                    },
            );
            let mut radius = (width * r.random_range(0.70..1.12))
                .min(0.64 * rise)
                .min((s.radius - root.xz().length()) * 0.84);
            let mut travel = s
                .reach(root, dir, radius)
                .min(rise * r.random_range(0.48..1.28))
                * r.random_range(0.57..0.98);
            if root.y < s.rim {
                let available = s.roots - root.xz().length();
                radius = radius.min(available * 0.70);
                travel = travel.min((available - radius).max(0.));
            }
            if radius < 0.003 {
                continue;
            }
            let pad = Shoot {
                root,
                radius,
                run: dir * travel,
                rise,
                angle: yaw,
                elbow: 0.,
                section: Section::Paddle { aspect },
            };
            if j == 0 {
                parent = pad;
            }
            emit(pad);
        }
    }
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, growth: &Growth, s: Canopy) {
    let g = a.part(Surface::Succulent, "other_prop");
    let emit = |shoot: Shoot| shoot.build(g);
    if o.variant % SPECIES == 8 {
        ribbed(o, growth, s, emit);
    } else {
        pads(o, growth, s, emit);
    }
}
