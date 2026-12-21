//! Fit each step to a pair of shoes. The turn of a planted shoe matters
//! even when the ankles are well separated. Work in plan, once per walk,
//! leaving vertical heel roll and toe lift to the existing sole profile.
use super::*;
use crate::scene::procedural_indoor::humans::{activity::binding::shoe_side, HumanSurface};

/// A capsule along the fitted shoe, in the ankle's bind frame.
#[derive(Clone, Copy)]
struct Shoe {
    heel: Vec3,
    toe: Vec3,
    radius: f32,
}
impl Shoe {
    fn placed(self, plant: Plant, sole: &Sole) -> Self {
        let (origin, orientation) = plant.foot(sole, 0., 0.);
        Self {
            heel: origin + orientation * self.heel,
            toe: origin + orientation * self.toe,
            ..self
        }
    }

    /// Extra distance needed to pass on the intended side of the support
    /// shoe. The four edges span the differences of the two centre lines.
    /// In the outward/forward plane, maximise the arc of the combined radii
    /// minus the outward clearance along each edge, including its endpoints.
    fn clearance(self, support: Self, outward: Vec3, margin: f32) -> f32 {
        let forward = outward.cross(Vec3::Y);
        let r = self.radius + support.radius + margin;
        let edge = |a: Vec3, b: Vec3| {
            let z = a.dot(forward);
            let dz = (b - a).dot(forward);
            let dx = (b - a).dot(outward);
            let t = if dz.abs() > 1e-5 {
                let tangent = -r * dz.signum() * dx / (dx * dx + dz * dz).sqrt();
                ((tangent - z) / dz).clamp(0., 1.)
            } else if dx > 0. {
                0.
            } else {
                1.
            };
            let distance = (z + dz * t).abs();
            if distance >= r {
                return 0.;
            }
            ((r * r - distance * distance).sqrt() - a.dot(outward) - t * dx).max(0.)
        };
        let a = self.heel - support.heel;
        let b = self.toe - support.heel;
        let c = self.toe - support.toe;
        let d = self.heel - support.toe;
        edge(a, b).max(edge(b, c)).max(edge(c, d)).max(edge(d, a))
    }
}

pub(super) struct Pair {
    shoes: [Shoe; 2],
    undo_toe: [Quat; 2],
    scale: f32,
}

impl Pair {
    pub(super) fn fit(body: &HumanAssembly, yaw: [Quat; 2], stature: f32) -> Self {
        let j = &body.local_joints;
        let ankles = [j[15], j[19]];
        let forward = [15, 19].map(|i| (j[i + 1] - j[i]).with_y(0.).normalize_or(Vec3::NEG_Z));
        let right = forward.map(|a| a.cross(Vec3::Y));
        let mut bounds = [(Vec3::INFINITY, Vec3::NEG_INFINITY); 2];
        for surface in [HumanSurface::Sole, HumanSurface::Shoes] {
            let Some(mesh) = body.parts.get(&surface) else {
                continue;
            };
            for &p in &mesh.positions {
                let p = Vec3::from(p);
                let i = shoe_side(p, ankles);
                let d = p - ankles[i];
                let local = Vec3::new(d.dot(forward[i]), d.y, d.dot(right[i]));
                let (lo, hi) = &mut bounds[i];
                *lo = lo.min(local);
                *hi = hi.max(local);
            }
        }
        let shoes = std::array::from_fn(|i| {
            let (lo, hi) = bounds[i];
            if !lo.is_finite() {
                return Shoe {
                    heel: Vec3::ZERO,
                    toe: forward[i] * 0.12,
                    radius: 0.057,
                };
            }
            let radius = (0.5 * (hi.z - lo.z)).clamp(0.036, 0.069);
            let centre = right[i] * (hi.z + lo.z) * 0.5 + Vec3::Y * (0.73 * lo.y + 0.27 * hi.y);
            Shoe {
                heel: centre + forward[i] * (lo.x + radius * 0.71),
                toe: centre + forward[i] * (hi.x - radius * 0.69),
                radius,
            }
        });
        Self {
            shoes,
            undo_toe: yaw.map(|q| q.inverse()),
            scale: stature / 1.75,
        }
    }
    fn heading(&self, p: Plant, side: usize) -> Quat {
        p.rotation * self.undo_toe[side]
    }

    pub(super) fn fit_steps(&self, steps: &mut [Step], soles: &[Sole; 2], step_m: f32) {
        // Keep the authored stops. Move only intermediate landings, sharing
        // a correction between adjacent feet where both can move.
        let mut feet = steps[0].feet;
        let last = steps.len() - 2;
        for backwards in [false, true] {
            for n in 0..=last {
                let k = if backwards { last - n } else { n };
                let i = steps[k].side;
                let left = if k == 0 {
                    feet[1 - i]
                } else {
                    steps[k - 1].landing
                };
                let right = steps[k].landing;
                let a = self.heading(left, 1 - i);
                let b = self.heading(right, i);
                let side = Vec3::X * [-1., 1.][i];
                let direction = a.slerp(b, 0.5) * side;
                let anchor = self.shoes[1 - i].placed(left, &soles[1 - i]);
                let moving = self.shoes[i].placed(right, &soles[i]);
                let required = moving.clearance(anchor, direction, 0.026 * self.scale);
                if required <= 0. {
                    continue;
                }
                let share = if k == 0 || k == last {
                    required
                } else {
                    0.5 * required
                };
                let shift =
                    |dir: Vec3| dir * (share / dir.dot(direction).max(0.55)).min(0.07 * self.scale);
                if k > 0 {
                    steps[k - 1].landing.position -= shift(a * side);
                }
                if k < last {
                    steps[k].landing.position += shift(b * side);
                }
            }
        }
        for step in steps {
            step.feet = feet;
            step.offset = self.swing(step, soles);
            let departure = feet[step.side];
            let travel = departure.position.distance(step.landing.position) / (2. * step_m);
            let turn = departure.rotation.angle_between(step.landing.rotation);
            step.excursion = travel.clamp(0., 1.15).max(0.34 * turn.min(1.));
            feet[step.side] = step.landing;
        }
    }

    fn swing(&self, step: &Step, soles: &[Sole; 2]) -> Vec3 {
        let i = step.side;
        let start = step.feet[i];
        let end = step.landing;
        let planted = step.feet[1 - i];
        let anchor = self.shoes[1 - i].placed(planted, &soles[1 - i]);
        let course = self.heading(start, i).slerp(self.heading(end, i), 0.5);
        let heading = self.heading(planted, 1 - i).slerp(course, 0.32);
        let axis = heading * (Vec3::X * [-1., 1.][i]);
        let forward = heading * Vec3::NEG_Z;
        let along = (end.position - start.position).dot(forward);
        let crossing = if along.abs() > 0.001 {
            ((planted.position - start.position).dot(forward) / along).clamp(0.18, 0.82)
        } else {
            0.5
        };
        // Fit a single smooth arc rather than pushing individual frames
        // apart. The result is shared by interpolation and random seeks.
        let shift = |t: f32| {
            let p = Plant {
                position: start.position.lerp(end.position, t),
                rotation: start.rotation.slerp(end.rotation, t),
            };
            let shoe = self.shoes[i].placed(p, &soles[i]);
            let w = 4. * t * (1. - t);
            shoe.clearance(anchor, axis, 0.019 * self.scale) / (w + 0.49 * w * (1. - w))
        };
        let mut offset = shift(crossing);
        for k in 1..12 {
            offset = offset.max(shift(k as f32 / 12.));
        }
        axis * offset.min(0.145 * self.scale)
    }
}
