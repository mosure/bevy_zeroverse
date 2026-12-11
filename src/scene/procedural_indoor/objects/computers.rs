//! Laptops are hinged assemblies with keyboards, bezels, ports and rubber feet.
use super::super::materials::input_housing::Housing;
use super::*;
pub mod exterior;
pub mod io;
pub mod lid;
mod palmrest;
pub mod speakers;

pub const LAPTOP_FAMILIES: u32 = 4;
pub(crate) const CASE_VERSION: u32 = 346;
const FITTED_CASE: u32 = 1 << 9;
pub(crate) const FAMILY_MASK: u32 = !(FITTED_CASE | io::FITTED_IO);

#[derive(Debug, Clone, serde::Serialize)]
pub struct LaptopProgram {
    pub hinge_radians: f32,
    pub aspect_ratio: f32,
    pub chassis_m: f32,
    pub bezel_m: f32,
    pub keyboard_fraction: f32,
    pub trackpad_fraction: f32,
    pub lid_m: f32,
    pub corner_m: f32,
    pub keyboard_columns: u32,
    /// Requested sockets across a fitted chassis, or marks per side on archived models.
    pub port_count: u32,
    pub speaker_grilles: bool,
}
pub fn parameters(o: &IndoorObject) -> LaptopProgram {
    let mut rng = stream(o.seed, 71);
    let mut program = LaptopProgram {
        hinge_radians: rng.random_range(1.48..2.28),
        aspect_ratio: rng.random_range(1.35..1.9),
        chassis_m: rng.random_range(0.008..0.023),
        bezel_m: rng.random_range(0.004..0.017),
        keyboard_fraction: rng.random_range(0.77..0.91),
        trackpad_fraction: rng.random_range(0.23..0.43),
        lid_m: rng.random_range(0.004..0.011),
        corner_m: rng.random_range(0.0015..0.008),
        keyboard_columns: rng.random_range(11..17),
        port_count: rng.random_range(1..5),
        speaker_grilles: rng.random_bool(0.6),
    };
    if o.variant & io::FITTED_IO != 0 {
        program.port_count += rng.random_range(0..3);
    }
    if o.variant & FITTED_CASE != 0 {
        // Active panels come in manufactured formats. The case, lid bezel,
        // keyboard, hinge and palm rest retain their independent dimensions.
        let format = super::super::domain::seed_unit(o.seed ^ u64::from_le_bytes(*b"PanelFmt"));
        program.aspect_ratio = match format {
            v if v < 0.40 => 16. / 9.,
            v if v < 0.84 => 16. / 10.,
            v if v < 0.96 => 3. / 2.,
            v if v < 0.985 => 4. / 3.,
            _ => 5. / 3.,
        };
    }
    program.keyboard_columns = super::keyboard::columns(
        o.size.x * program.keyboard_fraction,
        program.keyboard_columns as usize,
        false,
    ) as u32;
    program
}
impl LaptopProgram {
    /// Physical depth of the base, excluding the open lid's rear overhang.
    pub fn chassis_depth_m(&self, o: &IndoorObject) -> f32 {
        Deck::fit(o, self).depth
    }

    /// Fitted device sockets, including the primary charge/dock receptacle.
    pub fn io_bank(&self, o: &IndoorObject) -> Option<io::Bank> {
        if o.kind != ObjectKind::Laptop || o.variant & io::FITTED_IO == 0 {
            return None;
        }
        io::Bank::fit(o, self, Deck::fit(o, self))
    }
}

pub fn lid_angle(o: &IndoorObject) -> f32 {
    parameters(o).hinge_radians
}

#[derive(Clone, Copy)]
struct Deck {
    height: f32,
    depth: f32,
    rear: f32,
}

/// Reserve the opened product before surface admission. The lid must cover the
/// keyboard when closed. Hinge angle changes the reservation, not the case depth.
pub(crate) fn install_case(o: &mut IndoorObject) {
    o.variant |= FITTED_CASE;
    let p = parameters(o);
    let height = lid::product_height(o, &p);
    let depth = closed_depth(o, height);
    let (sin, cos) = (p.hinge_radians - FRAC_PI_2).sin_cos();
    o.size.y = p.chassis_m + 0.008 + height * cos;
    o.size.z = 0.014 + depth + height * sin.max(0.);
}

fn closed_depth(o: &IndoorObject, height: f32) -> f32 {
    height
        + super::super::domain::metric_quantile(
            super::super::domain::seed_unit(o.seed ^ u64::from_le_bytes(*b"Lid2Deck")) as f32,
            [0.002, 0.003, 0.008, 0.018, 0.028],
        )
}

impl Deck {
    fn fit(o: &IndoorObject, p: &LaptopProgram) -> Self {
        let tilt = p.hinge_radians - FRAC_PI_2;
        let fitted = o.variant & FITTED_CASE != 0;
        let nominal = if fitted {
            lid::product_height(o, p)
        } else {
            o.size.x / p.aspect_ratio
        };
        let height = nominal
            .min((o.size.y - p.chassis_m - 0.008) / tilt.cos())
            .min((o.size.z - 0.114) / tilt.sin().max(0.001));
        let sweep = tilt.sin().max(0.) * height;
        let depth = (o.size.z - sweep - 0.014).max(0.10);
        Self {
            height,
            depth: if fitted {
                depth.min(closed_depth(o, nominal))
            } else {
                depth
            },
            rear: -o.size.z * 0.5 + sweep + 0.008,
        }
    }
}

impl Deck {
    fn lid_transform(self, program: &LaptopProgram) -> Transform {
        Transform::from_xyz(0., program.chassis_m + 0.004, self.rear)
            .with_rotation(Quat::from_rotation_x(FRAC_PI_2 - program.hinge_radians))
    }
}

/// Centre of the open panel, shared by the front glass and rear enclosure.
pub(crate) fn laptop_screen_center(o: &IndoorObject) -> Vec3 {
    let p = parameters(o);
    let deck = Deck::fit(o, &p);
    let lid = deck.lid_transform(&p);
    lid.transform_point(Vec3::Y * (deck.height * 0.5))
}

pub(super) fn laptop(a: &mut Assembly, o: &IndoorObject, version: u32) {
    let label = o.kind.class_name();
    let program = parameters(o);
    let width = o.size.x;
    let chassis = program.chassis_m;
    let stock = Housing::for_object(o);
    let angle = program.hinge_radians;
    // Envelope includes the backward lid sweep; base stays fully on its support.
    let tilt = angle - FRAC_PI_2;
    let deck = Deck::fit(o, &program);
    let enclosure = (version >= exterior::INTRODUCED)
        .then(|| exterior::Enclosure::fit(o, &program, &stock, deck));
    let screen_height = deck.height;
    let base_depth = deck.depth;
    let hinge_z = deck.rear;
    let bank = io::Bank::fit(o, &program, deck);
    palmrest::build(a, o, &program, &stock, deck, bank.as_ref(), version);
    let lid = deck.lid_transform(&program);
    let hinge = lid.translation;
    use super::super::motion::{construction as motion, MotionKind};
    let moving = a.motion_selected(MotionKind::Prop, o.seed)
        && a.motion_policy
            .as_ref()
            .is_some_and(|p| p.prop_rotation_degrees > 0.);
    let mut leaf = Assembly::default();
    let dest = if moving { &mut leaf } else { &mut *a };
    if version >= lid::INTRODUCED {
        let rear = enclosure.map_or(exterior::RearCover::PLAIN, |e| e.rear_cover);
        lid::build(dest, o, &program, &stock, deck, lid, rear);
    } else {
        legacy_lid(dest, o, &program, &stock, screen_height, lid);
    }
    if moving {
        let mut r = stream(o.seed, 0x4c49444d);
        let limit = a
            .motion_policy
            .as_ref()
            .unwrap()
            .prop_rotation_degrees
            .to_radians();
        let angle = (r.random_range(0.45..1.0) + tilt).min(limit);
        let mut joint = motion::rigid(MotionKind::Prop, o.seed, hinge, Vec3::X, angle, Vec3::ZERO);
        joint.frame = lid;
        joint.attachment = Some("contact_laptop_hinge".into());
        a.articulated(leaf, joint);
    }
    if let Some(e) = enclosure {
        e.hinge.build(a, o, &stock, hinge, moving);
    } else {
        let hinge_label = moving.then(|| format!("{label}#contact_laptop_hinge"));
        let mesh = a.part(Surface::Chrome, hinge_label.as_deref().unwrap_or(label));
        for side in [-1., 1.] {
            mesh.cylinder(
                0.006,
                0.037,
                Transform::from_translation(hinge + Vec3::X * side * width * 0.33)
                    .with_rotation(Quat::from_rotation_z(FRAC_PI_2)),
            );
        }
    }
    for side in [-1., 1.] {
        for end in [0.08, 0.87] {
            a.part(Surface::Rubber, label).cylinder(
                0.008,
                0.003,
                Transform::from_xyz(side * width * 0.40, 0.0015, hinge_z + base_depth * end),
            );
        }
        if bank.is_none() {
            for port in 0..program.port_count {
                a.box_part(
                    Surface::Ink,
                    label,
                    Vec3::new(
                        side * (width * 0.5 + 0.0001),
                        chassis * 0.55 + 0.003,
                        hinge_z + base_depth * (0.17 + port as f32 * 0.13),
                    ),
                    Vec3::new(0.001, 0.003, 0.011),
                    0.0,
                );
            }
        }
    }
    super::keyboard::laptop(a, o, &program, hinge_z, base_depth, version);
    if program.speaker_grilles && version < speakers::INTRODUCED {
        for side in [-1., 1.] {
            for row in 0..18 {
                a.box_part(
                    Surface::Ink,
                    label,
                    Vec3::new(
                        side * width * 0.47,
                        chassis + 0.0032,
                        hinge_z + base_depth * (0.14 + row as f32 * 0.026),
                    ),
                    Vec3::new(width * 0.018, 0.0004, 0.0008),
                    0.,
                );
            }
        }
    }
}

fn legacy_lid(
    dest: &mut Assembly,
    o: &IndoorObject,
    program: &LaptopProgram,
    stock: &Housing,
    screen_height: f32,
    lid: Transform,
) {
    let label = o.kind.class_name();
    let bezel = program.bezel_m;
    let width = o.size.x;
    let metal = stock.surface;
    dest.part(metal, &stock.case_label(o)).cuboid(
        Vec3::new(width, screen_height, program.lid_m),
        program.corner_m.min(program.lid_m * 0.35),
        lid.with_translation(lid.transform_point(Vec3::Y * screen_height * 0.5)),
    );
    displays::screen_cover(
        dest,
        metal,
        Surface::Screen,
        label,
        Vec3::new(width - bezel * 2., screen_height - bezel * 2., 0.0016),
        0.,
        lid.with_translation(lid.transform_point(Vec3::new(
            0.,
            screen_height * 0.5,
            program.lid_m * 0.5 + 0.0004,
        ))),
    );
    dest.part(Surface::Ink, label).ellipsoid(
        Vec3::splat(0.0018),
        Transform::from_translation(lid.transform_point(Vec3::new(
            0.0,
            screen_height - bezel * 0.45,
            program.lid_m * 0.5 + 0.001,
        ))),
    );
}

pub mod displays;
pub(super) use displays::display;
pub(crate) use displays::low_mount_clearance;
pub(crate) use displays::monitor_power_port_local;
pub use displays::{display_geometry, display_parameters, DisplayGeometry, DisplayProgram};
