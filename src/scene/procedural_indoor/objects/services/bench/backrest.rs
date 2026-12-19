//! The rear datum is the back of the boards or pads. Positive Z faces the
//! occupant. Posts bear on the seat crossmembers and meet the rear of the stock.
use super::*;
use crate::scene::procedural_indoor::geometry::housing_station;

const VERSION: u32 = 448;
const CONTACT: f32 = 0.0015;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum BackrestStyle {
    Panel,
    RaisedRail,
    OpenSlats,
    Upholstered,
    DividedPads,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct Backrest {
    pub style: BackrestStyle,
    pub pieces: usize,
    pub width_m: f32,
    /// Occupied height and clearance above the seat, measured along the rake.
    pub face_height_m: f32,
    pub lower_edge_m: f32,
    pub depth_m: f32,
    pub gap_m: f32,
    pub top_slat_ratio: f32,
    pub tilt_radians: f32,
    pub rear_z_at_seat_m: f32,
    pub post_width_m: f32,
    pub post_depth_m: f32,
}

impl Backrest {
    pub fn for_version(o: &IndoorObject, p: &BenchProgram, version: u32) -> Option<Self> {
        if version < VERSION || !p.backed {
            return None;
        }
        let model = if o.variant == CLUB {
            o.finish_seed.unwrap_or(o.seed)
        } else {
            o.seed
        };
        let mut r = stream(model, u64::from_le_bytes(*b"BenchBck"));
        let s = o.size;
        let upholstered = matches!(p.seat, Surface::FabricAlt | Surface::Leather);
        let width_limit = if p.arms {
            // Clear the two end arms and their rear feet.
            0.92 * s.x - 0.056_f32.min(s.x * 0.07)
        } else {
            0.984 * s.x
        };
        let width_m = (s.x * r.random_range(0.84..0.984_f32)).min(width_limit);
        let style = if upholstered {
            if width_m > 0.90 && width_m / p.divisions as f32 > 0.35 && r.random_bool(0.56) {
                BackrestStyle::DividedPads
            } else {
                BackrestStyle::Upholstered
            }
        } else {
            match r.random_range(0..100) {
                0..52 => BackrestStyle::OpenSlats,
                52..78 => BackrestStyle::RaisedRail,
                _ => BackrestStyle::Panel,
            }
        };
        let depth_m = if upholstered {
            r.random_range(0.035..0.078_f32)
        } else {
            r.random_range(0.017..0.043_f32)
        }
        .min(s.z * 0.18);
        let post_width_m = r
            .random_range(0.026..0.046_f32)
            .min(width_m - 2. * p.span.x * s.x);
        let post_depth_m = r.random_range(0.014..0.027_f32).min(s.z * 0.066);
        let available = s.y - p.seat_height;
        let tilt_radians = p.back_tilt.min((0.15 * s.z / available).atan());
        let (sin, cos) = tilt_radians.sin_cos();
        let top = (available - r.random_range(0.006..0.020) - depth_m * sin) / cos;
        let fraction = match style {
            BackrestStyle::RaisedRail => r.random_range(0.40..0.65),
            BackrestStyle::Upholstered | BackrestStyle::DividedPads => r.random_range(0.10..0.40),
            _ => r.random_range(0.06..0.35),
        };
        let lower_edge_m = top * fraction;
        let face_height_m = top - lower_edge_m;
        let (pieces, gap_m) = match style {
            BackrestStyle::DividedPads => {
                // A molded seat defines a sitting position. A continuous seat
                // can carry several back pads at an independently sampled pitch.
                let count = if p.divisions > 1 {
                    p.divisions
                } else {
                    (width_m / r.random_range(0.44..0.69)).round().clamp(2., 4.) as usize
                };
                (count, r.random_range(0.012..0.044))
            }
            BackrestStyle::OpenSlats => {
                let count = (face_height_m / r.random_range(0.069..0.123))
                    .round()
                    .clamp(2., 5.) as usize;
                (
                    count,
                    r.random_range(0.009..0.033_f32)
                        .min(face_height_m / count as f32 * 0.33),
                )
            }
            _ => (1, 0.),
        };
        let rail = Self::carrier_depth(style, post_depth_m);
        let rear_z_at_seat_m = (-s.z * r.random_range(0.32..0.42_f32))
            .max(-0.493 * s.z + sin * top + rail + post_depth_m);
        Some(Self {
            style,
            pieces,
            width_m,
            face_height_m,
            lower_edge_m,
            depth_m,
            gap_m,
            top_slat_ratio: if style == BackrestStyle::OpenSlats {
                r.random_range(0.88..1.48)
            } else {
                1.
            },
            tilt_radians,
            rear_z_at_seat_m,
            post_width_m,
            post_depth_m,
        })
    }

    fn carrier_depth(style: BackrestStyle, post_depth_m: f32) -> f32 {
        if style == BackrestStyle::DividedPads {
            post_depth_m
        } else {
            0.
        }
    }

    fn frame(self, seat_height: f32) -> Transform {
        Transform::from_xyz(0., seat_height, self.rear_z_at_seat_m)
            .with_rotation(Quat::from_rotation_x(-self.tilt_radians))
    }

    fn slat_height(self) -> f32 {
        (self.face_height_m - (self.pieces - 1) as f32 * self.gap_m)
            / ((self.pieces - 1) as f32 + self.top_slat_ratio)
    }

    pub(super) fn build(
        self,
        a: &mut Assembly,
        o: &IndoorObject,
        p: &BenchProgram,
        (finish, hardware): (Surface, Surface),
        bearing_y: f32,
        cut: Vec2,
    ) {
        let tf = self.frame(p.seat_height);
        let label = o.kind.class_name();
        let member = |g: &mut Geometry, at: Vec3, size: Vec3, horizontal: bool, uv: Vec2| {
            let mut pose = tf * Transform::from_translation(at);
            let mut section = size;
            if horizontal {
                pose.rotation *= Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2);
                section = Vec3::new(size.y, size.x, size.z);
            }
            super::super::stock::member(g, section, pose, uv);
        };
        let rail = Self::carrier_depth(self.style, self.post_depth_m);
        let rail_rear = if rail > 0. { CONTACT - rail } else { 0. };
        let post_z = rail_rear + CONTACT - self.post_depth_m * 0.5;
        let (sin, cos) = self.tilt_radians.sin_cos();
        let foot = (bearing_y - p.seat_height - post_z * sin) / cos;
        let top = self.lower_edge_m + self.face_height_m;
        let post_top = if self.style == BackrestStyle::DividedPads {
            let rail_y = self.lower_edge_m + self.face_height_m * 0.48;
            let rail_h = (self.face_height_m * 0.30).min(0.088);
            member(
                a.part(hardware, label),
                Vec3::new(0., rail_y, CONTACT - 0.5 * rail),
                Vec3::new(self.width_m - 0.055, rail_h, rail),
                true,
                cut,
            );
            rail_y + rail_h * 0.40
        } else if self.style == BackrestStyle::Upholstered {
            // Bolt into the flat rear portion, below the rounded upper corners.
            self.lower_edge_m + self.face_height_m * 0.65
        } else {
            top - 0.40 * self.slat_height().min(0.055)
        };
        let g = a.part(hardware, label);
        for side in [-1., 1.] {
            member(
                g,
                Vec3::new(side * p.span.x * o.size.x, (foot + post_top) * 0.5, post_z),
                Vec3::new(self.post_width_m, post_top - foot, self.post_depth_m),
                false,
                cut + Vec2::X * (side + 1.),
            );
        }

        let fabric = terrace::fabric(o);
        let g = a.part(finish, fabric.as_deref().unwrap_or(label));
        if matches!(
            self.style,
            BackrestStyle::Upholstered | BackrestStyle::DividedPads
        ) {
            self.pads(g, tf, p.roundness, o.seed, cut);
        } else {
            let height = self.slat_height();
            let mut cuts = TimberCuts::new(o.seed, u64::from_le_bytes(*b"BenchCut"));
            for i in 0..self.pieces {
                let h = if i + 1 == self.pieces {
                    height * self.top_slat_ratio
                } else {
                    height
                };
                let y = self.lower_edge_m + i as f32 * (height + self.gap_m) + h * 0.5;
                member(
                    g,
                    Vec3::new(0., y, 0.5 * self.depth_m),
                    Vec3::new(self.width_m, h, self.depth_m),
                    true,
                    if i == 0 { cut } else { cuts.origin() },
                );
            }
        }
    }

    fn pads(self, g: &mut Geometry, frame: Transform, roundness: f32, seed: u64, cut: Vec2) {
        let n = self.pieces as f32;
        let width = (self.width_m - (n - 1.) * self.gap_m) / n;
        let half = Vec2::new(width, self.face_height_m) * 0.5;
        let depth = self.depth_m;
        let edge = (depth * 0.32).min(half.min_element() * 0.17);
        let rings = [
            (0., half - edge),
            (edge * 0.70, half),
            (depth - edge, half),
            (depth, half - edge),
        ];
        // Sixteen angular stations on the broad pad face. Keep its padded face,
        // curved boxing and rear contact as one closed, metrically charted mesh.
        let outline: [Vec2; 16] = std::array::from_fn(|i| housing_station(roundness, 2 * i));
        let axis = frame.rotation * Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        let mut blank = Geometry::default();
        blank.padded_housing_outline(&rings, &outline, Transform::from_rotation(axis));
        let mut cuts = TimberCuts::new(seed, u64::from_le_bytes(*b"BenchPad"));
        for i in 0..self.pieces {
            let x = -self.width_m * 0.5 + width * 0.5 + i as f32 * (width + self.gap_m);
            let at = frame.transform_point(Vec3::new(x, self.lower_edge_m + half.y, 0.));
            g.append_translated(&blank, at, if i == 0 { cut } else { cuts.origin() });
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod optical;
#[cfg(test)]
mod tests;
