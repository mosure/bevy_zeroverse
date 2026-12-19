//! Connected scaffold limbs, secondary branches and leaf-bearing shoots.
//! True gaps in the crown are shared by RGB, depth, semantic and shadow passes.
use super::*;
use crate::scene::procedural_indoor::geometry::Geometry;
use std::f32::consts::TAU;
mod blade;
mod broadleaf;
mod evergreen;
mod flush;
#[cfg(test)]
mod tests;
mod whorls;

struct Crown<'a> {
    tree: &'a Canopy,
    x: Vec3,
    z: Vec3,
    wood: Geometry,
    foliage: [Geometry; 2],
    flush: flush::Flush,
    form: Option<blade::Form>,
}

impl Crown<'_> {
    fn point(&self, at: Vec2, y: f32) -> Vec3 {
        self.tree.root + self.x * at.x + self.z * at.y + Vec3::Y * (self.tree.height * y)
    }

    fn target(&self, angle: f32, reach: f32, y: f32) -> Vec3 {
        self.point(Vec2::from_angle(angle) * reach, y)
    }

    fn shoot(&mut self, base: Vec3, tip: Vec3, r: &mut impl Rng) {
        let length = base.distance(tip);
        let outward = (tip - base).xz().normalize_or(Vec2::X);
        let side = Vec3::new(-outward.y, 0., outward.x);
        let forward = Vec3::new(outward.x, 0., outward.y);
        let bowed = base.lerp(tip, 0.5) + Vec3::Y * (length * r.random_range(-0.08..0.13));
        let gauge = (0.014 * length).clamp(0.0035, 0.011);
        self.wood
            .tapered_tube(&[base, bowed, tip], gauge, gauge * 0.32, 3);
        let count = r.random_range(7..=12);
        let leaf = length * r.random_range(0.33..0.60);
        let reach = if self.tree.planting.is_some() {
            // Keep young shoots and short lateral forks clothed, including on
            // taller specimens. The crown itself bounds the final leaf span.
            (1.16 * leaf).clamp(0.112, 0.26)
        } else {
            leaf.clamp(0.075, 0.25)
        }
        .min(self.tree.radius * 0.14)
        .min((self.tree.root.y + self.tree.height - base.y.max(bowed.y).max(tip.y)) * 0.85);
        let fall = self.flush.fall;
        let width = reach
            * r.random_range(0.27..0.47)
            * if self.tree.planting.is_some() {
                1.14 - fall
            } else {
                1.
            };
        let (reach, width) = match &self.form {
            Some(form) => {
                let length = form.length(self.tree, [base, bowed, tip], reach);
                (length, width * (reach / length))
            }
            None => (reach, width),
        };
        let stock = usize::from(r.random_bool(0.27));
        let pitch = r.random_range(-0.55..0.45) - 1.9 * fall;
        for i in 0..count {
            let t = (i as f32 + r.random_range(0.12..0.88)) / count as f32;
            let start = if t < 0.5 {
                base.lerp(bowed, t * 2.)
            } else {
                bowed.lerp(tip, t * 2. - 1.)
            };
            let sign = if i % 2 == 0 { 1. } else { -1. };
            let d = (side * sign
                + forward * r.random_range(0.25..1.1)
                + Vec3::Y * (pitch + r.random_range(-0.39..0.48)))
            .normalize();
            let taper = (1. - 0.46 * t) * r.random_range(0.77..1.0);
            blade::emit(
                &mut self.foliage[stock],
                start,
                start + d * (reach * taper),
                width * taper,
                r.random_range(-0.9..0.9),
                self.form.as_ref(),
            );
        }
        if let Some(flowers) = &mut self.flush.bloom {
            flowers.at_tip(self.tree, base, tip);
        }
    }

    fn bough(&mut self, from: Vec3, angle: f32, reach: f32, y: f32, r: &mut impl Rng) {
        let t = self.tree;
        let conifer = t.habit == Habit::Conifer;
        let end = self.target(angle, reach, y);
        let elbow =
            from.lerp(end, 0.49) + Vec3::Y * (t.height * if conifer { -0.014 } else { -0.031 });
        let radius = from.distance(end) * if conifer { 0.025 } else { 0.033 };
        self.wood
            .tapered_tube(&[from, elbow, end], radius, radius * 0.18, 6);
        if conifer {
            self.evergreen_bough(from, elbow, end, r);
            return;
        }
        let forks = r.random_range(4..=6);
        for j in 0..forks {
            let u = (j as f32 + r.random_range(0.2..0.8)) / forks as f32;
            let sign = if j % 2 == 0 { 1. } else { -1. };
            let start = if u < 0.5 {
                from.lerp(elbow, 0.54 + u * 0.92)
            } else {
                elbow.lerp(end, (u - 0.50) * 2.)
            };
            let a = angle + sign * r.random_range(0.20..0.68) * (1. - 0.37 * u);
            let spread = reach * (0.59 + 0.46 * u);
            let h = (y + r.random_range(-0.029..0.042)).clamp(t.clear_stem + 0.057, 0.915);
            let fork = self.target(a, spread, h);
            let gauge = start.distance(fork) * 0.019;
            self.wood
                .tapered_tube(&[start, fork], gauge, gauge * 0.26, 5);
            let shoots = r.random_range(4..=6);
            for k in 0..shoots {
                let f = (k as f32 + 0.43) / shoots as f32;
                let lean = if k % 2 == 0 { -1. } else { 1. };
                let az = a + lean * r.random_range(0.12..0.38);
                let reach = (spread * (0.76 + 0.24 * f) + r.random_range(0.055..0.115)).min(0.82);
                // Only the flexible ends of an arching bough hang down.
                // The inner shoots still grow up through the canopy.
                let drop = self.flush.fall * f * (0.60 + 0.40 * u);
                let rise = r.random_range(-0.01..0.064) - drop;
                let tip = self.target(az, reach, (h + rise).clamp(t.clear_stem + 0.045, 0.94));
                self.shoot(start.lerp(fork, f), tip, r);
            }
        }
    }
}

pub(super) fn build(tree: &Canopy, a: &mut Assembly) {
    let mut r = stream(tree.seed, u64::from_le_bytes(*b"TreeLimb"));
    let rotation = Quat::from_rotation_y(tree.yaw);
    let flush = flush::Flush::sample(tree);
    let label = flush.label;
    let mut crown = Crown {
        tree,
        x: rotation * Vec3::X * tree.radius,
        z: rotation * Vec3::Z * (tree.radius * tree.narrow),
        wood: std::mem::take(a.part(Surface::Bark, "plant")),
        foliage: [Surface::Leaf, Surface::LeafLight]
            .map(|surface| std::mem::take(a.part(surface, label))),
        form: blade::Form::sample(tree, flush.fall),
        flush,
    };
    let conifer = tree.habit == Habit::Conifer;
    let Leader {
        trunk,
        terminal,
        bud,
        phase,
    } = if tree.planting.is_some() && !conifer {
        crown.broadleaf(&mut r)
    } else {
        crown.upright(&mut r)
    };
    let bend = terminal.lerp(bud, 0.45) + Vec3::Y * (0.009 * tree.height);
    crown
        .wood
        .tapered_tube(&[terminal, bend, bud], trunk * 0.10, trunk * 0.03, 4);
    for i in 0..4 {
        let angle = phase + 2.4 * i as f32;
        let base = bend.lerp(bud, i as f32 / 4.);
        let end = crown.target(
            angle,
            r.random_range(0.08..0.19),
            r.random_range(0.933..0.965),
        );
        if conifer {
            crown.needle_spray(base, end, 0.19 * base.distance(end), angle * 0.09, 0);
        } else {
            crown.shoot(base, end, &mut r);
        }
    }
    let tip = bud.with_y(tree.root.y + tree.height);
    let top_width = (tree.height * 0.009).min(0.055);
    blade::emit(&mut crown.foliage[1], bud, tip, top_width, phase, None);
    *a.part(Surface::Bark, "plant") = crown.wood;
    for (surface, g) in [Surface::Leaf, Surface::LeafLight]
        .into_iter()
        .zip(crown.foliage)
    {
        *a.part(surface, label) = g;
    }
    if let Some(flowers) = crown.flush.bloom {
        flowers.append(a);
    }
}

struct Leader {
    trunk: f32,
    terminal: Vec3,
    bud: Vec3,
    phase: f32,
}

impl Crown<'_> {
    /// Evergreens and archived trees retain a single central leader.
    fn upright(&mut self, mut r: impl Rng) -> Leader {
        let tree = self.tree;
        let drift = Vec2::from_angle(r.random_range(0.0..TAU));
        let root = tree.root - 0.037 * Vec3::Y;
        // A tilted first ring sinks one side of the bark below the root
        // allowance. Keep the shaft plumb up to the first evergreen whorl.
        let lean = if tree.planting.is_some() {
            Vec2::ZERO
        } else {
            drift * 0.032
        };
        let low = self.point(lean, tree.clear_stem);
        let flat = tree.habit == Habit::FlatTopped;
        let shoulder = if flat { 0.65 } else { 0.69 };
        let leader_end = if flat { 0.81 } else { 0.965 };
        let middle = self.point(
            drift * 0.065 + drift.perp() * r.random_range(-0.07..0.07),
            shoulder,
        );
        let terminal = self.point(drift * r.random_range(0.02..0.13), leader_end);
        let trunk = tree.height * r.random_range(0.014..0.026);
        self.wood
            .tapered_tube(&[root, low, middle, terminal], trunk, trunk * 0.1, 9);
        let leader_at = |h: f32| {
            if h < shoulder {
                low.lerp(middle, (h - tree.clear_stem) / (shoulder - tree.clear_stem))
            } else {
                middle.lerp(terminal, (h - shoulder) / (leader_end - shoulder))
            }
        };
        let phase = r.random_range(0.0..TAU);
        let conifer = tree.habit == Habit::Conifer;
        if conifer && tree.planting.is_some() {
            self.whorls(phase, leader_at, &mut r);
        } else {
            let levels = if conifer {
                (tree.height / r.random_range(0.64..0.89))
                    .round()
                    .clamp(5., 12.) as usize
            } else {
                r.random_range(9..=13)
            };
            for i in 0..levels {
                let u = i as f32 / (levels - 1) as f32;
                let highest = if flat { 0.80 } else { 0.89 };
                let takeoff = tree.clear_stem + u * (highest - tree.clear_stem);
                let branches = if conifer { r.random_range(4..=6) } else { 1 };
                for j in 0..branches {
                    let angle = phase
                        + i as f32 * 2.40
                        + TAU * j as f32 / branches as f32
                        + r.random_range(-0.25..0.25);
                    let (reach, tip_y) = match tree.habit {
                        Habit::Conifer => (0.12 + 0.72 * (1. - u).powf(0.79), takeoff + 0.055),
                        Habit::Spreading => {
                            (0.67 + 0.11 * (u * 4.).sin() - 0.37 * u, 0.51 + 0.39 * u)
                        }
                        Habit::Vase => (0.72 - 0.44 * u, 0.67 + 0.24 * u),
                        Habit::FlatTopped => (0.78 - 0.25 * u, 0.85 + 0.066 * u),
                    };
                    self.bough(
                        leader_at(takeoff),
                        angle,
                        reach * r.random_range(0.80..1.0),
                        tip_y + r.random_range(-0.019..0.018),
                        &mut r,
                    );
                }
            }
        }
        // A flat crown ends in an off-axis fork. The other forms retain a central
        // leader. Young shoots surround the bud that establishes the real apex.
        let bud = self.point(drift * if flat { 0.39 } else { 0.09 }, 0.982);
        Leader {
            trunk,
            terminal,
            bud,
            phase,
        }
    }
}
