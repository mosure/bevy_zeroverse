//! Give tight terraces a boundary without infringing on the dining approach.
//! All placement happens in local paving coordinates, including the clearances.
use super::*;

const MARGIN: f32 = 0.065;
const SCREEN: f32 = 0.094;
const MIN_TROUGH: f32 = 0.33;

#[derive(Debug, Clone, Copy, PartialEq)]
struct Trough {
    stock: Surface,
    height: f32,
    depth: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Screen {
    stock: Surface,
    height: f32,
    boards: usize,
    fill: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(in super::super) struct Divider {
    /// +Z points towards the lot line, +X follows the long edge of the box.
    outward: Vec2,
    center: Vec2,
    length: f32,
    trough: Option<Trough>,
    screen: Option<Screen>,
}

impl Dining {
    /// Where the approach to a free end or the gap between chairs
    /// reaches the rim of the paving, in local parcel coordinates.
    fn landing(&self, p: &Parcel) -> (Vec2, Vec2) {
        let dir = Vec2::from_angle(-self.angle).rotate(match &self.furniture {
            Furniture::Picnic { .. } => Vec2::NEG_X,
            Furniture::Cafe(cafe) => cafe.entrance(),
        });
        let half = p.size * 0.5;
        let run = (half - self.local_center * dir.signum()) / dir.abs().max(Vec2::splat(1e-6));
        let normal = if run.x <= run.y { Vec2::X } else { Vec2::Y };
        (
            self.local_center + dir * run.min_element(),
            normal * dir.signum(),
        )
    }

    /// Reserve a continuous 76 cm wide approach to the apron. Include
    /// the *oblique* run beyond the furniture, even on very deep plots.
    pub(super) fn with_access(&self, p: &Parcel) -> Rect {
        let half = p.size * 0.5;
        let (landing, _) = self.landing(p);
        let margin = Vec2::splat(0.38);
        Rect::from_corners(
            self.reserved.min.min(landing - margin).max(-half),
            self.reserved.max.max(landing + margin).min(half),
        )
    }

    pub(in super::super) fn approach(&self, p: &Parcel) -> streets::Entrance {
        let (point, normal) = self.landing(p);
        let gap = self.with_access(p);
        let side = normal.perp().abs() * 0.38;
        let local = point.clamp(gap.min + side, gap.max - side);
        let rotation = Vec2::from_angle(-p.yaw);
        streets::Entrance {
            threshold: p.center + rotation.rotate(local),
            outward: rotation.rotate(normal),
            width: 0.76,
        }
    }
}

impl Divider {
    pub(in super::super) fn fit(
        p: &Parcel,
        dining: &Dining,
        bed: &[IndoorObject],
        version: u32,
    ) -> Option<Self> {
        if version < OPEN_EDGE_VERSION || p.kind != 2 || !bed.is_empty() {
            return None;
        }
        let mut r = stream(p.seed, u64::from_le_bytes(*b"CafeEdge"));
        if r.random_bool(0.26) {
            return None;
        }
        let away = Vec2::from_angle(p.yaw).rotate(p.center).normalize_or_zero();
        let half = p.size * 0.5;
        let occupied = dining.with_access(p);
        // Prefer deep strips facing away from the primary building. Keep
        // an open route from the end of the picnic table or the broadest
        // gap between chairs to the edge of the paving.
        let (_, outward, available) = [Vec2::X, Vec2::NEG_X, Vec2::Y, Vec2::NEG_Y]
            .into_iter()
            .filter_map(|n| {
                let gap = n.abs().dot(half - occupied.half_size()) - n.dot(occupied.center());
                let available = gap - 2. * MARGIN;
                (available >= SCREEN).then(|| {
                    let score = r.random::<f32>() + 0.55 * n.dot(away) + 0.67 * available.min(0.84);
                    (score, n, available)
                })
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))?;
        let plant = available >= MIN_TROUGH && r.random_bool(0.83);
        let screened = !plant || (available >= MIN_TROUGH + SCREEN && r.random_bool(0.45));
        let allowance = if screened { SCREEN } else { 0. };
        let trough = plant.then(|| Trough {
            stock: [
                Surface::Metal,
                Surface::Terracotta,
                Surface::WoodEdge,
                Surface::Concrete,
            ][r.random_range(0..4)],
            height: r.random_range(0.27..0.68),
            depth: r.random_range(MIN_TROUGH..=(available - allowance).clamp(MIN_TROUGH, 0.78)),
        });
        let screen = screened.then(|| Screen {
            stock: if r.random_bool(0.64) {
                Surface::WoodEdge
            } else {
                Surface::Metal
            },
            height: r.random_range(0.86..1.62),
            boards: if r.random_bool(0.26) {
                r.random_range(2..=3)
            } else {
                r.random_range(4..=9)
            },
            fill: r.random_range(0.43..0.86),
        });
        let depth = trough.map_or(0., |t| t.depth) + allowance;
        let along = outward.perp();
        let span = half.dot(along.abs()) - MARGIN;
        let length = (2. * span * r.random_range(0.41..0.99)).min(r.random_range(2.27..3.46));
        let edge = half.dot(outward.abs()) - MARGIN - depth * 0.5;
        let offset = (span - length * 0.5) * r.random_range(-0.98..0.98);
        Some(Self {
            outward,
            center: outward * edge + along * offset,
            length,
            trough,
            screen,
        })
    }

    pub(in super::super) fn build(&self, a: &mut Assembly, p: &Parcel, seed: u64) {
        let base = ground::Frame::new(p.center, p.yaw).point(self.center, ground::PATIO);
        let yaw = p.yaw + self.outward.x.atan2(self.outward.y);
        let rotation = Quat::from_rotation_y(yaw);
        let origin = Transform::from_translation(base).with_rotation(rotation);
        let frame =
            |at| Transform::from_translation(origin.transform_point(at)).with_rotation(rotation);
        if let Some(t) = self.trough {
            let z = if self.screen.is_some() {
                -SCREEN * 0.5
            } else {
                0.
            };
            ground::trough(
                a,
                frame(Vec3::Z * z),
                Vec3::new(self.length, t.height, t.depth),
                t.stock,
                p.seed,
                planting::collection(seed),
            );
        }
        let Some(s) = self.screen else { return };
        let z = self.trough.map_or(0., |t| t.depth * 0.5);
        let stock = |s| exterior::label(s, "other_structure", p.seed);
        let post = a.part(Surface::Metal, &stock(Surface::Metal));
        let span = self.length - 0.080;
        let runs = if span > 2.24 { 2 } else { 1 };
        for i in 0..=runs {
            let x = (i as f32 / runs as f32 - 0.5) * span;
            post.cuboid(
                Vec3::new(0.066, s.height + 0.009, 0.066),
                0.,
                frame(Vec3::new(x, (s.height - 0.009) * 0.5, z)),
            );
        }
        let boards = a.part(s.stock, &stock(s.stock));
        let bottom = self.trough.map_or(0.11, |t| t.height - 0.055);
        let pitch = (s.height - bottom - 0.036) / s.boards as f32;
        let rise = (pitch * s.fill).min(0.15);
        for i in 0..s.boards {
            // Penetrate the post centres. The boards' end faces stay
            // buried and their sides never coincide with the uprights.
            let y = s.height - 0.036 - rise * 0.5 - i as f32 * pitch;
            boards.cuboid(Vec3::new(span, rise, 0.038), 0., frame(Vec3::new(0., y, z)));
        }
    }

    pub(in super::super) fn measure(divider: Option<&Self>, out: &mut Vec<(&'static str, f32)>) {
        let trough = divider.and_then(|d| d.trough);
        let screen = divider.and_then(|d| d.screen);
        out.push((
            "exterior_patio_raised_planters",
            u8::from(trough.is_some()) as f32,
        ));
        out.push(("exterior_patio_screens", u8::from(screen.is_some()) as f32));
        if let Some(edge) = divider {
            out.push(("exterior_patio_divider_length_m", edge.length));
        }
        if let Some(s) = screen {
            out.push(("exterior_patio_screen_height_m", s.height));
        }
    }
}
