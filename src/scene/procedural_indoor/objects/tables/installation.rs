//! Fit the manufactured components to the desk, without resampling the top,
//! desk height, finish, or any other furniture in the room.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub(crate) enum Control {
    Rocker,
    Pair,
    Memory,
}

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub(crate) struct Installation {
    pub oval: bool,
    pub inverted: bool,
    pub stages: u8,
    pub column_depth_m: f32,
    pub glide_height_m: f32,
    pub foot_height_m: f32,
    pub foot_width_m: f32,
    pub foot_taper: f32,
    pub glide_spacing: f32,
    pub panel_gap_m: f32,
    pub control: Option<Control>,
}

impl DeskFrame {
    pub(crate) fn installation(&self, o: &IndoorObject, version: u32) -> Option<Installation> {
        if version < FITTED_SUPPORT_VERSION {
            return None;
        }
        let mut rng = stream(o.seed, u64::from_le_bytes(*b"liftbase"));
        let raised = is_raised_desk(o);
        let mut r = stream(o.seed, u64::from_le_bytes(*b"liftkeys"));
        Some(Installation {
            oval: rng.random_bool(0.31),
            inverted: rng.random_bool(0.35),
            stages: if rng.random_bool(if raised { 0.74 } else { 0.22 }) {
                3
            } else {
                2
            },
            column_depth_m: self.post_width_m * rng.random_range(0.73..1.26),
            glide_height_m: rng.random_range(0.008..0.017),
            foot_height_m: rng.random_range(0.023..0.047),
            foot_width_m: self.post_width_m * rng.random_range(1.15..1.43),
            foot_taper: rng.random_range(0.89..1.),
            glide_spacing: rng.random_range(0.70..0.84),
            panel_gap_m: if self.modesty.is_some() && rng.random_bool(0.38) {
                rng.random_range(0.023..0.105)
            } else {
                0.
            },
            control: raised.then(|| match r.random_range(0..10) {
                0..=2 => Control::Rocker,
                3..=5 => Control::Pair,
                _ => Control::Memory,
            }),
        })
    }
}

impl Installation {
    pub(super) fn build(
        &self,
        a: &mut impl StructureSink,
        o: &IndoorObject,
        desk: &DeskFrame,
        outline: &[Vec2],
        top: f32,
    ) {
        let label = o.kind.class_name();
        let post = desk.post_width_m;
        let mut half = o.size.x * desk.leg_span * 0.5;
        let mut z = -o.size.z * desk.rear_setback;
        let rail = Vec2::new(post * 0.6, o.size.z * 0.17);
        for _ in 0..16 {
            if [-half, half].into_iter().all(|x| {
                let at = Vec2::new(x, z);
                supports_outline(outline, at - rail, at + rail, 0.004)
            }) {
                break;
            }
            half *= 0.88;
            z *= 0.88;
        }
        let foot = o.size.z * desk.foot_fraction;
        // Leave a bearing under even the furthest offset column. Keep both
        // glides within the shoe and both shoe ends inside the furniture box.
        let reach = (foot * self.foot_taper - self.column_depth_m) * 0.5 - 0.005;
        let shift = (o.size.z - foot) * 0.5;
        let center = (z - z.clamp(-reach, reach)).clamp(-shift, shift);
        let sole = self.glide_height_m;
        let base = sole + self.foot_height_m;
        let end = top - 0.014;
        let travel = end - base;
        let seam = desk.sleeve_fraction;
        let cuts = if self.stages == 2 {
            [0., seam, 1., 1.]
        } else {
            [0., seam * 0.58, 0.5 + seam * 0.39, 1.]
        };
        let taper = |i: u8| {
            let index = if self.inverted {
                self.stages - 1 - i
            } else {
                i
            };
            1. - 0.22 * f32::from(index) / f32::from(self.stages - 1)
        };
        for x in [-half, half] {
            for sign in [-1., 1.] {
                let at = Vec3::new(
                    x,
                    sole * 0.5,
                    center + sign * foot * self.glide_spacing * 0.5,
                );
                a.part(Surface::Rubber, label).section(
                    at,
                    Vec3::new(post * 0.74, sole, 0.042),
                    self.oval,
                    1.,
                );
            }
            let metal = a.part(desk.metal, label);
            metal.section(
                Vec3::new(x, sole + self.foot_height_m * 0.5, center),
                Vec3::new(self.foot_width_m, self.foot_height_m + 0.003, foot),
                false,
                self.foot_taper,
            );
            for i in 0..self.stages {
                let width = taper(i);
                let lo = base + cuts[usize::from(i)] * travel;
                let hi = base + cuts[usize::from(i) + 1] * travel;
                metal.section(
                    Vec3::new(x, (lo + hi) * 0.5, z),
                    Vec3::new(post * width, hi - lo + 0.004, self.column_depth_m * width),
                    self.oval,
                    1.,
                );
            }
            metal.cuboid(
                Vec3::new(rail.x * 2., 0.018, rail.y * 2.),
                0.002,
                Transform::from_xyz(x, top - 0.007, z),
            );
        }
        let beam_depth = self.column_depth_m * 0.54;
        let beam = 2. * half - post * taper(self.stages - 1) * if self.oval { 0.68 } else { 0.94 };
        a.box_part(
            desk.metal,
            label,
            Vec3::new(0., top - 0.046, z),
            Vec3::new(beam, 0.044, beam_depth),
            0.003,
        );
        if let Some(panel) = &desk.modesty {
            let width = (2. * half - post) * (1. - panel.end_inset);
            let rear = z - beam_depth * 0.5;
            let reach = (o.size.z * 0.08).min(rear + o.size.z * 0.5 - panel.thickness_m - 0.005);
            let gap = self.panel_gap_m.min(width * 0.33);
            let drop = panel.drop_m;
            for sign in [-1., 1.] {
                a.box_part(
                    desk.metal,
                    label,
                    Vec3::new(sign * width * 0.34, top - 0.045, rear - reach * 0.5),
                    Vec3::new(0.022, 0.024, reach + 0.004),
                    0.,
                );
            }
            let center = Vec3::new(
                0.,
                top - 0.025 - drop * 0.5,
                rear - reach - panel.thickness_m * 0.5,
            );
            let mut screen = |x, w| {
                a.box_part(
                    panel.surface,
                    label,
                    center.with_x(x),
                    Vec3::new(w, drop, panel.thickness_m),
                    0.003,
                )
            };
            if gap > 0. {
                for sign in [-1., 1.] {
                    screen(sign * (width + gap) * 0.25, (width - gap) * 0.5);
                }
            } else {
                screen(0., width);
            }
        }
        if let Some(control) = self.control {
            control.build(a, o, top, outline, half - rail.x, z + beam_depth * 0.5);
        }
    }
}

impl Control {
    fn build(
        self,
        a: &mut impl StructureSink,
        o: &IndoorObject,
        top: f32,
        outline: &[Vec2],
        bay: f32,
        beam_front: f32,
    ) {
        let mut rng = stream(o.seed, u64::from_le_bytes(*b"keymount"));
        let label = o.kind.class_name();
        let (keys, width) = match self {
            Self::Rocker => (1, 0.050),
            Self::Pair => (2, 0.069),
            Self::Memory => (5, 0.126),
        };
        let half = Vec2::new(
            width * rng.random_range(0.46..0.56),
            rng.random_range(0.015..0.025),
        );
        let x = f32::min(
            o.size.x * rng.random_range(0.14..0.33),
            (bay - half.x - 0.006).max(0.),
        ) * if rng.random_bool(0.5) { 1. } else { -1. };
        // The front is the intersection of the convex half-planes facing
        // +Z. Test the further of the two corners on each sloping edge.
        let mut front = o.size.z * 0.5;
        for (&a, &b) in outline.iter().zip(outline.iter().cycle().skip(1)) {
            let e = b - a;
            if e.x < 0. {
                let at = if e.y > 0. { x + half.x } else { x - half.x };
                front = front.min(a.y + (0.016 * e.length() + e.y * (at - a.x)) / e.x);
            }
        }
        if front - 2. * half.y <= beam_front {
            return;
        }
        let h = rng.random_range(0.018..0.028);
        let center = Vec3::new(x, top - h * 0.5 + 0.002, front - half.y);
        a.box_part(
            Surface::Rubber,
            label,
            center,
            Vec3::new(half.x * 2., h, half.y * 2.),
            0.003,
        );
        let pitch = half.x * 1.72 / keys as f32;
        for i in 0..keys {
            let dx = (i as f32 - (keys - 1) as f32 * 0.5) * pitch;
            a.box_part(
                Surface::Plastic,
                label,
                Vec3::new(x + dx, center.y - 0.001, front + 0.0015),
                Vec3::new(pitch * 0.74, h * 0.48, 0.004),
                0.,
            );
        }
    }
}
