//! Freestanding reference books and lever files. A loaded holder is one
//! supported instance, like a stack, with individually bound copies inside.
use super::{contents::Content, *};

pub(crate) const VERSION: u32 = 500;
const HOLDER: u32 = 1 << 10;
const FILES: u32 = 1 << 11;
const COUNT_MASK: u32 = 0x0f;

pub(crate) fn installed(o: &IndoorObject, version: u32) -> bool {
    version >= VERSION && o.kind == ObjectKind::Books && o.variant & HOLDER != 0
}

/// Choose a real trim size that fits the available depth. Preserve the
/// number of copies when reconstructing the mesh from the manifest.
pub(crate) fn dimensions(files: bool, depth: f32, r: &mut impl Rng) -> Option<(u32, Vec3)> {
    let (n, width, height, depth) = if files {
        let full = depth >= 0.246 && r.random_bool(0.72);
        let (h, d) = if full {
            (0.325..0.351, 0.241_f32..0.283)
        } else {
            (0.243..0.266, 0.171..0.207)
        };
        let limit = d.end.min(depth);
        if d.start >= limit {
            return None;
        }
        (
            r.random_range(2..=5),
            r.random_range(0.044..0.078),
            r.random_range(h),
            r.random_range(d.start..limit),
        )
    } else {
        let limit = depth.min(0.240);
        if limit <= 0.125 {
            return None;
        }
        let depth = r.random_range(0.125..limit);
        (
            r.random_range(3..=8),
            r.random_range(0.023..0.044),
            r.random_range((depth * 1.25).max(0.174)..(depth * 1.65).min(0.326)),
            depth,
        )
    };
    let variant = HOLDER | n | if files { FILES } else { 0 };
    Some((variant, Vec3::new(0.024 + n as f32 * width, height, depth)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Frame {
    Timber,
    BentSheet,
    Wire,
}

#[derive(serde::Serialize)]
pub(crate) struct ShelfSet {
    pub(crate) files: bool,
    pub(crate) frame: Frame,
    pub(crate) copies: Vec<Content>,
    stock: Surface,
    base_m: f32,
    end_m: f32,
    rise_m: f32,
    rake: f32,
}

impl ShelfSet {
    pub(crate) fn printed(&self) -> impl Iterator<Item = usize> + '_ {
        self.copies.iter().filter_map(|copy| copy.jacket_slot)
    }

    pub(crate) fn sample(o: &IndoorObject) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"BookRest"));
        let files = o.variant & FILES != 0;
        let n = (o.variant & COUNT_MASK).clamp(2, 8) as usize;
        let s = o.size;
        let (frame, stock, base_m, end_m) = match r.random_range(0..3) {
            0 => {
                let gauge = r.random_range(0.008..0.014);
                (Frame::Timber, Surface::Wood, gauge, gauge)
            }
            1 => {
                let gauge = r.random_range(0.0016..0.0033);
                (Frame::BentSheet, Surface::Metal, gauge, gauge)
            }
            _ => (
                Frame::Wire,
                if r.random_bool(0.40) {
                    Surface::Chrome
                } else {
                    Surface::Metal
                },
                r.random_range(0.004..0.009),
                r.random_range(0.004..0.0075),
            ),
        };
        let rise_m = s.y * r.random_range(0.39..0.76);
        let rake = r.random_range(0.12..0.68);
        let mut copies = Vec::with_capacity(n);
        let matched = if !files && r.random_bool(0.45) {
            r.random_range(2..=n)
        } else {
            0
        };
        let edition: u64 = r.random();
        let height = s.y - base_m;
        let spacing = r.random_range(0.0004..0.0014);
        let inside = s.x - 2. * end_m - (n + 1) as f32 * spacing;
        // A partly returned book can lean on the last upright copy. Its
        // upper inner corner touches that copy, the lower one the base.
        let mut angle = 0_f32;
        let mut last_height = height;
        if !files && n > matched && r.random_bool(0.48) {
            let tilt = r.random_range(0.16_f32..0.34);
            let h = height * r.random_range(0.73..0.90);
            // Leave enough room for real bindings. The mass centre needs
            // to lie on the loaded side of the bottom contact corner.
            let remaining = inside - h * tilt.sin();
            let w = remaining / n as f32;
            if w >= 0.016 && w < h * tilt.sin() {
                angle = tilt;
                last_height = h;
            }
        }
        let (sin, cos) = angle.sin_cos();
        let pitch = (inside - last_height * sin) / n as f32;
        let direction = if r.random_bool(0.5) { -1. } else { 1. };
        let drift = if files { 0.06 } else { 0.21 };
        let mut edge = end_m + spacing - s.x * 0.5;
        let mut carry = 0.;
        for i in 0..n {
            let last = i + 1 == n;
            let step = if i + 2 >= n {
                0.
            } else {
                pitch * r.random_range(-drift..drift)
            };
            let width = pitch + step - carry;
            carry = step;
            let series = i < matched;
            let scale = if last && angle > 0. {
                last_height / height
            } else if series || i == 0 || (angle > 0. && i == n - 2) {
                1.
            } else if files {
                r.random_range(0.965..1.)
            } else {
                r.random_range(0.74..1.)
            };
            let depth = (s.z - 0.008) * if files || series { 1. } else { scale };
            let spine = s.z * 0.5 - r.random_range(0.001..0.007);
            let seed = r.random();
            let size = Vec3::new(
                if last { width / cos } else { width },
                height * scale,
                depth,
            );
            let shift = if last && angle > 0. {
                // Close the normal gap to the neighbouring copy at the
                // point of contact, leaving only the binding seam.
                last_height * sin - spacing + 0.0002
            } else {
                0.
            };
            let x = edge + width * 0.5 + shift;
            let y = base_m + if last { size.x * sin * 0.5 } else { 0. };
            let at = Vec3::new(direction * x, y, spine - depth * 0.5);
            let mut copy = Content::upright_book(seed, size, at, 0.);
            if last {
                copy.lean = direction * angle;
            }
            if files {
                copy.file = Some(filing::Folder::sample(o.seed, seed, size));
            } else if series {
                copy.edition = Some(edition);
            }
            edge += width + spacing;
            copies.push(copy);
        }
        series::dress_with(
            &mut copies,
            VERSION,
            crate::scene::procedural_indoor::objects::literature::collection::prints(o),
        );
        Self {
            files,
            frame,
            copies,
            stock,
            base_m,
            end_m,
            rise_m,
            rake,
        }
    }

    pub(crate) fn build(&self, a: &mut Assembly, o: &IndoorObject, version: u32) {
        let s = o.size;
        let mut cuts = TimberCuts::new(o.seed, 0);
        let label = o.kind.class_name();
        let base = self.base_m;
        a.board(
            &mut cuts,
            (self.stock, label),
            Vec3::Y * (base * 0.5),
            Vec3::new(s.x, base, s.z),
            base.min(0.005) * 0.22,
            GrainAxis::X,
        );
        for side in [-1., 1.] {
            let x = side * (s.x - self.end_m) * 0.5;
            let half = s.z * 0.44;
            let h = self.rise_m;
            let g = a.part(self.stock, label);
            if self.frame == Frame::Wire {
                let bend = half * 0.27;
                let pt = |y, z| Vec3::new(x, base + y, z);
                g.planar_tube(
                    &[
                        pt(0., -half),
                        pt(h - bend, -half),
                        pt(h - bend * 0.29, -half + bend * 0.29),
                        pt(h, -half + bend),
                        pt(h, half - bend),
                        pt(h - bend * 0.29, half - bend * 0.29),
                        pt(h - bend, half),
                        pt(0., half),
                    ],
                    self.end_m * 0.5,
                    8,
                    Vec3::X,
                );
            } else {
                let y = h * 0.5;
                let profile = [
                    Vec2::new(-y, -half),
                    Vec2::new(y, -half),
                    Vec2::new(y, half),
                    Vec2::new(-y + h * self.rake, half),
                    Vec2::new(-y, half * (1. - self.rake)),
                ];
                let tf = Transform::from_xyz(x, base + y, 0.)
                    .with_rotation(Quat::from_rotation_z(-FRAC_PI_2));
                g.profile_slab(&profile, self.end_m, self.end_m.min(0.004) * 0.18, tf);
            }
        }
        for c in &self.copies {
            contents::build(a, o, c, version);
        }
    }
}
