//! Installed geometry for human-powered and motorized cardio stations.
//! Local +Z is the user's forward axis for both products and their floor clearances.
use super::*;
use crate::scene::procedural_indoor::materials::appliance_panel::{Film, Glyph};
mod cycle;
mod treadmill;

#[derive(Serialize)]
pub(crate) enum Equipment {
    Cycle(CycleFit),
    Treadmill(BeltFit),
}

#[derive(Serialize)]
pub(crate) struct CycleFit {
    form: CycleForm,
    rear_drive: bool,
    radius: f32,
    saddle_height: f32,
    saddle_setback: f32,
    /// Fixed axis shared by the frame, crank, pedal targets, swept
    /// bounds and pose sampler. Older builds used the chassis length.
    #[serde(skip_serializing_if = "Option::is_none")]
    crank_center: Option<Vec3>,
    bar_span: f32,
    crank_angle: f32,
    readout: Option<Readout>,
    frame: Surface,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize)]
pub(crate) enum CycleForm {
    Flywheel,
    StepThrough,
    SpokedTrainer,
}

/// A coordinated fleet can contain a second purchase lot. All retry positions
/// for a station use the same stock and the same physical footprint.
pub(crate) fn cycle_lot(room: u64, station: usize) -> u64 {
    let mut mixture = stream(room, u64::from_le_bytes(*b"CycleMix"));
    let share = mixture.random_range(-0.12..0.47_f64);
    if stream(room, u64::from_le_bytes(*b"CycleBay") ^ station as u64).random::<f64>() < share {
        mixture.random()
    } else {
        room
    }
}

pub(crate) fn cycle_variant(lot: u64) -> u32 {
    stream(lot, u64::from_le_bytes(*b"CycleSKU")).random_range(3..=5)
}

pub(crate) const HANDLE_VERSION: u32 = 548;
pub(crate) const HANDLE_RADIUS_M: f32 = 0.016;
const HANDLE_HALF_M: f32 = 0.061;

/// Angle from the horizontal towards the outer end of a grip. The
/// two ends belong to one model, even when the saddle is adjusted.
pub(crate) fn handle_rise(o: &IndoorObject) -> f32 {
    let mut model = stream(
        o.finish_seed.unwrap_or(o.seed),
        u64::from_le_bytes(*b"FoamGrip"),
    );
    model.random_range(match o.variant {
        4 => 0.144..0.322,
        5 => 0.018..0.096,
        _ => 0.053..0.217,
    })
}

impl CycleFit {
    pub(crate) fn crank(&self, size: Vec3) -> Vec3 {
        self.crank_center
            .unwrap_or_else(|| Vec3::new(0., 0.292, -0.044 * size.z))
    }
    pub(crate) fn wheel(&self, s: Vec3) -> Vec3 {
        let end = if self.rear_drive { -1. } else { 1. };
        Vec3::new(0., 0.124 + self.radius, end * s.z * 0.245)
    }
    pub(crate) fn moving_bounds(&self, size: Vec3) -> [(Vec3, Vec3); 2] {
        let crank = self.crank(size);
        // 155 mm crank throw, the level 103 mm pedal and lateral axle/plate.
        let a = Vec3::new(0.210, 0.170, 0.208);
        let wheel = self.wheel(size);
        let b = Vec3::new(0.078, self.radius, self.radius);
        [(crank - a, crank + a), (wheel - b, wheel + b)]
    }
    fn bars(&self, size: Vec3) -> Vec3 {
        Vec3::new(
            0.,
            size.y - 0.105,
            size.z
                * if self.form == CycleForm::StepThrough {
                    0.13
                } else {
                    0.205
                },
        )
    }
    fn grip_offset(&self, side: f32) -> Vec3 {
        match self.form {
            CycleForm::StepThrough => Vec3::new(-0.009 * side, 0.055, -0.102),
            CycleForm::SpokedTrainer => Vec3::new(-0.045 * side, -0.038, 0.12),
            CycleForm::Flywheel => Vec3::new(-0.034 * side, 0.046, 0.118),
        }
    }
    pub(crate) fn pedal_end(&self, size: Vec3, side: f32) -> Vec3 {
        let (sin, cos) = self.crank_angle.sin_cos();
        self.crank(size) + side * Vec3::new(0.127, sin * 0.155, cos * 0.155)
    }
    /// Saddle top, and the pedal tops and grip centres in rider left/right
    /// order. These are in the equipment's +Z-forward metric frame.
    pub(crate) fn contacts(&self, size: Vec3, version: u32) -> (Vec3, [Vec3; 2], [Vec3; 2]) {
        let seat = Vec3::new(
            0.,
            self.saddle_height + 0.016 + 0.043 * 0.5,
            -self.saddle_setback,
        );
        let pedals =
            [1., -1.].map(|side| self.pedal_end(size, side) + Vec3::new(side * 0.038, 0.014, 0.));
        let grips = [1., -1.].map(|side| {
            let mut center = self.bars(size)
                + Vec3::X * (side * self.bar_span * 0.5)
                + self.grip_offset(side) * 0.76;
            if version >= HANDLE_VERSION {
                // Leave space for the inboard thumb and display. On a
                // narrow chassis the cap still fits inside the footprint.
                let limit = (0.5 * size.x - HANDLE_HALF_M - 0.007).max(0.);
                center.x = side * (center.x.abs() + 0.026).max(0.161).min(limit);
                // The inline stem can be lower than the ends of a
                // swept bar. Give the knees room below a low grip.
                center.y += 0.14 * ((0.428 - (center.y - seat.y)) / 0.21).clamp(0., 1.);
                let cap = if self.form == CycleForm::StepThrough {
                    0.036
                } else {
                    0.030
                };
                center.y = center.y.min(size.y - cap);
                if self.form == CycleForm::StepThrough {
                    // A swept bar starts farther forward than the grip.
                    // Keep the thumb ahead of a tall rider's raised knee,
                    // with room to wrap the hand around the sleeve.
                    center.z += 0.08 * size.z + 0.105;
                } else {
                    // A short return on the drop ends keeps small riders
                    // from having to slide off the back of the cushion.
                    center.z -= 0.010;
                }
            }
            center
        });
        (seat, pedals, grips)
    }
}

#[derive(Serialize)]
pub(crate) struct BeltFit {
    rise: f32,
    belt_width: f32,
    console_width: f32,
    screen_tilt: f32,
    readout: Readout,
    grip_reach: f32,
    frame: Surface,
}

impl BeltFit {
    fn deck(&self, length: f32) -> Transform {
        Transform::from_xyz(0., 0.16 + length * self.rise * 0.5, 0.)
            .with_rotation(Quat::from_rotation_x(-self.rise.atan()))
    }
    fn belt_ends(&self, length: f32) -> [f32; 2] {
        [-length * 0.472, length * 0.292]
    }
    pub(crate) fn belt(&self, size: Vec3) -> (Transform, Vec2) {
        let length = size.z * 0.965;
        let [start, end] = self.belt_ends(length);
        (
            self.deck(length) * Transform::from_xyz(0., 0.091, (start + end) * 0.5),
            Vec2::new(self.belt_width, end - start),
        )
    }
}

// Each model has a range of stem heights above its original chassis.
// Sample separately so saddle, wheel, cranks and finish retain their draws.
pub(crate) fn extra_stem(o: &IndoorObject, version: u32) -> f32 {
    if version >= HANDLE_VERSION && o.kind == ObjectKind::StationaryBike {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"DockStem"));
        let nominal = if o.variant == 4 { 0.054 } else { 0.066 };
        nominal + r.random_range(-0.009..0.009)
    } else {
        0.
    }
}
pub(crate) fn parameters(o: &IndoorObject) -> Equipment {
    installed(o, bevy_zeroverse_capture::GENERATOR_VERSION)
}
pub(crate) fn installed(o: &IndoorObject, version: u32) -> Equipment {
    let mut shape = stream(o.seed, u64::from_le_bytes(*b"CardioFt"));
    let mut finish = stream(
        o.finish_seed.unwrap_or(o.seed),
        u64::from_le_bytes(*b"FrameLot"),
    );
    let frame = [Surface::Metal, Surface::Accent, Surface::Paint][finish.random_range(0..3)];
    let fitted = version >= HANDLE_VERSION;
    match o.kind {
        ObjectKind::StationaryBike => Equipment::Cycle(CycleFit {
            form: match o.variant {
                4 => CycleForm::StepThrough,
                5 => CycleForm::SpokedTrainer,
                _ => CycleForm::Flywheel,
            },
            rear_drive: finish.random_bool(0.42),
            radius: finish.random_range(0.175..0.238),
            saddle_height: (o.size.y - extra_stem(o, version)).max(1.08_f32.min(o.size.y))
                * shape.random_range(0.68..0.78)
                - if fitted { 0.061 } else { 0. },
            saddle_setback: o.size.z * shape.random_range(0.13..0.20)
                - if fitted { 0.031 } else { 0. },
            // Leave ankle travel at bottom dead centre and room between
            // the saddle post and the inside thigh at top dead centre.
            crank_center: fitted.then_some(Vec3::new(0., 0.31, 0.06 - 0.044 * o.size.z)),
            bar_span: o.size.x * finish.random_range(0.63..0.89),
            crank_angle: shape.random_range(0.0..std::f32::consts::TAU),
            readout: finish
                .random_bool(0.78)
                .then(|| Readout::sample(&mut shape, false)),
            frame,
        }),
        ObjectKind::Treadmill => Equipment::Treadmill(BeltFit {
            rise: shape.random_range(0.009..0.072),
            belt_width: o.size.x * shape.random_range(0.60..0.72),
            console_width: o.size.x * shape.random_range(0.68..0.93),
            screen_tilt: shape.random_range(0.35..0.77),
            readout: Readout::sample(&mut shape, true),
            grip_reach: o.size.z * shape.random_range(0.16..0.28),
            frame,
        }),
        _ => unreachable!("expected cardio equipment"),
    }
}

pub(crate) const BELT_ROLLER_RADIUS: f32 = 0.047;
pub(crate) fn driven_station(a: &mut Assembly, o: &IndoorObject, version: u32) {
    match installed(o, version) {
        Equipment::Cycle(fit) => cycle::build(a, o, fit, true, version),
        Equipment::Treadmill(fit) => treadmill::build(a, o, fit, true),
    }
}
pub(super) fn build(a: &mut Assembly, o: &IndoorObject, version: u32) {
    match installed(o, version) {
        Equipment::Cycle(mut fit) => {
            if version < 349 {
                fit.form = CycleForm::Flywheel;
            }
            cycle::build(a, o, fit, false, version);
        }
        Equipment::Treadmill(fit) => treadmill::build(a, o, fit, false),
    }
}

#[derive(Clone, Copy, Serialize)]
struct Readout {
    film: Film,
    seconds: u16,
}

impl Readout {
    fn sample(r: &mut impl Rng, powered: bool) -> Self {
        let film = if r.random_bool(0.32) {
            if powered {
                Film::DarkWindow
            } else {
                Film::BlankLcd
            }
        } else if powered {
            Film::Led
        } else {
            Film::ReflectiveLcd
        };
        Self {
            film,
            seconds: if r.random_bool(0.60) {
                0
            } else {
                r.random_range(1..3600)
            },
        }
    }

    /// Opaque tiled readout facing the operator. The timer shares the existing
    /// filtered instrument atlas across every machine and digit in a room.
    fn build(self, a: &mut Assembly, label: &str, screen: Transform, size: Vec2) {
        let face = a.part(Surface::Ink, &self.film.label(label));
        let mins = (self.seconds / 60) as u8;
        let secs = (self.seconds % 60) as u8;
        let timer = [
            Glyph::Number(mins / 10),
            Glyph::Number(mins % 10),
            Glyph::Colon,
            Glyph::Number(secs / 10),
            Glyph::Number(secs % 10),
        ];
        let edges = [-0.5, -0.28, -0.06, 0.06, 0.28, 0.5];
        for (glyph, e) in timer.into_iter().zip(edges.windows(2)) {
            let corners = [(e[0], -0.5), (e[1], -0.5), (e[1], 0.5), (e[0], 0.5)];
            // Looking along +Z, the operator's right lies on local -X.
            face.vertex_quad(
                corners
                    .map(|(x, z)| screen.transform_point(Vec3::new(-x * size.x, 0., z * size.y))),
                [screen.rotation * Vec3::Y; 4],
                glyph.uvs(),
            );
        }
    }
}

pub(crate) fn display_film(o: &IndoorObject) -> Option<Film> {
    match parameters(o) {
        Equipment::Cycle(fit) => fit.readout.map(|r| r.film),
        Equipment::Treadmill(fit) => Some(fit.readout.film),
    }
}
