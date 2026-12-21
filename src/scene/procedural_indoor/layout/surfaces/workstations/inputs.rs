//! A display, keyboard and pointer form a single operator position. A
//! desk may also provide a bare dock or rely on the laptop's own keys.
use super::*;
use crate::scene::procedural_indoor::placement::rotated_half;
use std::ops::Range;

impl IndoorManifest {
    /// The one-sided desk path calls this with just the displays which
    /// actually fit. The two sides of a bench already have separate stations.
    pub(in super::super) fn fit_display_inputs(
        &mut self,
        desk: &IndoorObject,
        screens: Range<usize>,
        laptop: bool,
        top: &[Vec2],
    ) {
        let main = screens.start;
        let screen = &self.objects[main];
        let mut r = stream(screen.seed, u64::from_le_bytes(*b"InputSet"));
        let provision =
            stream(self.seed, u64::from_le_bytes(*b"HotDesks")).random_range(0.02..0.135);
        if r.random_bool(if laptop { 0.25 } else { provision }) {
            return;
        }
        let local = |p: Vec3| desk.transform().rotation.inverse() * (p - desk.position);
        let seat = screen.interaction_target;
        let viewer = seat.map(|k| local(self.objects[k].position));
        let sign = if viewer.is_some_and(|p| p.z < 0.) {
            -1.
        } else {
            1.
        };
        let count = screens.len() as f32;
        let center = self.objects[screens]
            .iter()
            .map(|o| local(o.position))
            .sum::<Vec3>()
            * (sign / count);
        // A single seat can be off-centre. Keep the keyboard closer to
        // the operator than to the centroid of a pair of unequal displays.
        let x = viewer.map_or(center.x, |v| center.x * 0.36 + v.x * sign * 0.64);
        let limit = desk.size.x * 0.24;
        let depth = desk.size.z;
        let station = Station {
            desk,
            top,
            seat,
            sign,
            center: x.clamp(-limit, limit) + r.random_range(-0.051..0.051),
            rear: center.z,
            front: (center.z + r.random_range(0.255..0.39)).clamp(0.12 * depth, 0.31 * depth),
        };
        let keyboard = !laptop || r.random_bool(0.54);
        station.inputs(self, main, keyboard, &mut r);
    }
}

#[derive(Clone, Copy)]
struct Keys {
    center: Vec2,
    span: f32,
}

impl Station<'_> {
    fn forward_limit(&self, x: f32, half: Vec2) -> f32 {
        tables::operator_edge(self.top, self.sign, x, half, 0.014)
            .min(self.desk.size.z * 0.5 - half.y - 0.014)
    }

    fn fit_keys(
        &self,
        scene: &mut IndoorManifest,
        screen: usize,
        side: f32,
        yaw: f32,
        size: Vec3,
        r: &mut ChaCha8Rng,
    ) -> Option<Keys> {
        let seed = scene.objects[screen].seed;
        let mut place = |center: Vec2, angle: f32, dims: Vec3, rng: &mut ChaCha8Rng| {
            self.fit(
                scene,
                ObjectKind::Keyboard,
                dims,
                (center, angle),
                Some(screen),
                rng,
            )
            .map(|_| Keys {
                center,
                span: rotated_half(dims.xz(), angle).x,
            })
        };
        for (dx, dz) in [
            (0., 0.),
            (-side * 0.06, 0.025),
            (0.035, -0.036),
            (-side * 0.10, -0.02),
        ] {
            if let Some(keys) = place(Vec2::new(self.center + dx, self.front + dz), yaw, size, r) {
                return Some(keys);
            }
        }
        // A broad stand, tablet or two angled screens can consume most
        // of the depth. Fit against the *user* edge. Keep a full keyboard
        // if possible, then offer a compact one from the same size range.
        let mut alt = stream(seed, u64::from_le_bytes(*b"ShortKey"));
        let reach = self.front + 0.115;
        let compact = Vec3::new(
            size.x.min(alt.random_range(0.285..0.364)),
            size.y,
            size.z.min(alt.random_range(0.106..0.128)),
        );
        for (dims, angle, offset) in [
            (size, yaw * 0.58, 0.0),
            (compact, yaw * 0.24, -0.044 * side),
            (compact, -yaw * 0.18, 0.079 * side),
            (compact, yaw * 0.06, -0.128 * side),
        ] {
            let half = rotated_half(dims.xz(), angle);
            let limit = self.desk.size.x * 0.5 - half.x - 0.027;
            if limit <= 0. {
                continue;
            }
            let x = (self.center + offset).clamp(-limit, limit);
            let front = (self.forward_limit(x, half) - alt.random_range(0.001..0.009)).min(reach);
            if front < self.rear.max(0.) + half.y {
                continue;
            }
            if let Some(keys) = place(Vec2::new(x, front), angle, dims, &mut alt) {
                return Some(keys);
            }
        }
        None
    }

    pub(super) fn inputs(
        &self,
        scene: &mut IndoorManifest,
        screen: usize,
        keyboard: bool,
        r: &mut ChaCha8Rng,
    ) {
        let side = if r.random_bool(0.83) { 1. } else { -1. };
        let size = sizing::loose(ObjectKind::Keyboard, r).unwrap();
        let yaw = r.random_range(-0.14..0.14);
        let mut keys = Keys {
            center: Vec2::new(self.center, self.front),
            span: 0.18,
        };
        if keyboard {
            let Some(actual) = self.fit_keys(scene, screen, side, yaw, size, r) else {
                // Leave the station available for docking when even a
                // compact keyboard has no usable space in front.
                return;
            };
            keys = actual;
        }
        let mouse = sizing::loose(ObjectKind::Mouse, r).unwrap();
        let gap = r.random_range(0.022..0.092);
        let advance = r.random_range(-0.075..0.055);
        for handed in [side, -side] {
            for (dz, clearance) in [(advance, gap), (0.035, 0.021), (-0.061, 0.026)] {
                let angle = yaw + r.random_range(-0.24..0.24);
                let extent = rotated_half(mouse.xz(), angle);
                let x = keys.center.x + handed * (keys.span + extent.x + clearance);
                let z = (keys.center.y + dz).min(self.forward_limit(x, extent));
                if z >= self.rear.max(0.) + extent.y
                    && x.abs() + extent.x < self.desk.size.x * 0.5
                    && self
                        .fit(
                            scene,
                            ObjectKind::Mouse,
                            mouse,
                            (Vec2::new(x, z), angle),
                            Some(screen),
                            r,
                        )
                        .is_some()
                {
                    return;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
