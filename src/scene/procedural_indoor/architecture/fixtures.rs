//! Coordinated luminaire construction, placement envelope and emitting area.
//! Installation stock is shared within a fitted space across all lighting paths.
use super::*;
use crate::scene::procedural_indoor::geometry::Geometry;
mod aperture;
mod linear;
pub(super) mod stock;
use aperture::Fitting;
pub use linear::{LinearFixture, LinearForm};
mod optics;
pub use optics::{optical_insert, OpticalInsert};
#[cfg(test)]
mod stock_tests;
#[cfg(test)]
mod tests;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
pub enum FixtureShape {
    Panel,
    Louver,
    Downlight,
    Drum,
    Ring,
    Tube,
}

#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct FixtureProgram {
    pub shape: FixtureShape,
    pub trim: Surface,
    pub finish: u8,
    pub depth_m: f32,
    pub border_fraction: f32,
    pub opening_fraction: f32,
    pub louver_pitch_m: f32,
}

/// The building's main installation. Use `parameters_at` for an actual mount.
pub fn parameters(scene: &IndoorManifest) -> FixtureProgram {
    FixtureProgram::sample(scene.seed)
}

impl FixtureProgram {
    fn sample(seed: u64) -> Self {
        let mut r = stream(seed, 7592);
        let shape = [
            FixtureShape::Panel,
            FixtureShape::Louver,
            FixtureShape::Downlight,
            FixtureShape::Drum,
            FixtureShape::Ring,
            FixtureShape::Tube,
        ][r.random_range(0..6)];
        FixtureProgram {
            shape,
            trim: [
                Surface::Metal,
                Surface::Chrome,
                Surface::Paint,
                Surface::WoodEdge,
            ][r.random_range(0..4)],
            finish: r.random_range(0..12),
            depth_m: r.random_range(0.045..0.12),
            border_fraction: r.random_range(0.05..0.13),
            opening_fraction: if shape == FixtureShape::Ring {
                // A continuous eased prior gives both broad bands and slim hoops
                // meaningful mass instead of mostly medium-width annuli.
                let t: f32 = r.random();
                0.24 + 0.70 * t * t * (3. - 2. * t)
            } else {
                r.random_range(0.60..0.82)
            },
            louver_pitch_m: r.random_range(0.07..0.18),
        }
    }
}

/// Circuit construction with deterministic, bounded fixture-level differences.
/// Geometry and photometry must consume the identical realized aperture.
pub fn parameters_at(scene: &IndoorManifest, position: Vec3) -> FixtureProgram {
    mount_program(scene, position, stock::program_at(scene, position))
}

fn mount_program(scene: &IndoorManifest, position: Vec3, mut p: FixtureProgram) -> FixtureProgram {
    let key = position.x.to_bits() as u64 | (position.z.to_bits() as u64) << 32;
    let mut r = stream(scene.seed ^ key, 0x4649585441504552);
    p.opening_fraction = if p.shape == FixtureShape::Ring {
        // Convex variation avoids clamped piles at either end of the annulus
        // prior. Keep thin luminous hoops as well as broad washer-like fixtures.
        p.opening_fraction * 0.75 + r.random_range(0.24..0.94) * 0.25
    } else {
        (p.opening_fraction + r.random_range(-0.14..0.12)).clamp(0.42, 0.93)
    };
    p.border_fraction *= r.random_range(0.65..1.35);
    p.louver_pitch_m *= r.random_range(0.65..1.40);
    p
}

fn cells(size: Vec3) -> (usize, f32, f32) {
    let length = size.x.max(size.z);
    let width = size.x.min(size.z);
    let count = (length / (width * 1.3)).floor().clamp(1., 6.) as usize;
    (
        count,
        length / count as f32,
        width.min(length / count as f32) * 0.46,
    )
}

/// Area of the downward emitting face, including the faceted circular meshes.
pub fn emitting_area(scene: &IndoorManifest) -> f32 {
    Fitting::new(scene, None).area()
}

pub fn emitting_area_at(scene: &IndoorManifest, position: Vec3) -> f32 {
    Fitting::new(scene, Some(position)).area()
}

/// Actual linear product fitted at this mount, if it uses the dimensioned stock.
pub fn linear_at(scene: &IndoorManifest, position: Vec3) -> Option<LinearFixture> {
    let batch = stock::Stock::at(scene, position);
    LinearFixture::fit(
        scene,
        batch.program.shape,
        Some(position),
        batch.installed_size(scene, position),
    )
}

pub fn size(scene: &IndoorManifest, position: Vec3) -> Vec3 {
    stock::Stock::at(scene, position).installed_size(scene, position)
}

fn area(p: &FixtureProgram, s: Vec3, insert: OpticalInsert) -> f32 {
    let inner = 1. - p.border_fraction * 2.;
    match p.shape {
        FixtureShape::Panel | FixtureShape::Louver => {
            s.x * s.z * inner * inner * insert.basket_width()
        }
        FixtureShape::Tube => s.x.max(s.z) * 0.92 * 4. * (s.x.min(s.z) * 0.09).min(s.y * 0.23),
        _ => {
            let (n, _, r) = cells(s);
            let area = 16. * (std::f32::consts::TAU / 32.).sin() * r * r;
            n as f32
                * area
                * match p.shape {
                    FixtureShape::Ring => 1. - p.opening_fraction.powi(2),
                    _ => (p.opening_fraction * insert.throat()).powi(2),
                }
        }
    }
}

pub(crate) fn beam_angles(scene: &IndoorManifest, index: usize, position: Vec3) -> (f32, f32) {
    optics::beam_angles(scene, index, &Fitting::new(scene, Some(position)))
}

/// Resolve the physical source once for each light built by rasterization or GI.
pub(crate) struct LightSource {
    pub(crate) position: Vec3,
    pub(crate) direction: Vec3,
    pub(crate) up: Vec3,
    pub(crate) angles: (f32, f32),
    pub(crate) area_m2: f32,
}

pub(crate) fn light_source(scene: &IndoorManifest, index: usize, p: Vec3) -> LightSource {
    let fitting = Fitting::new(scene, Some(p));
    let rotation = if super::ceiling::CeilingGrid::lamp_at(scene, p).is_some() {
        Quat::IDENTITY
    } else {
        super::fixture_layout::rotation_for(scene, p, fitting.program.shape)
    };
    let direction = rotation * Vec3::NEG_Y;
    LightSource {
        position: p + direction * (fitting.size.y * 0.5 + 0.006),
        direction,
        up: rotation * Vec3::Z,
        angles: optics::beam_angles(scene, index, &fitting),
        area_m2: fitting.area(),
    }
}

/// Outside the emitting aperture, shared by direct lighting and GI.
pub fn emitter(scene: &IndoorManifest, position: Vec3) -> Vec3 {
    position + direction(scene, position) * (size(scene, position).y * 0.5 + 0.006)
}

/// Seeded circuit orientation shared by mesh construction and placement audits.
pub fn rotation(scene: &IndoorManifest, position: Vec3) -> Quat {
    if super::ceiling::CeilingGrid::lamp_at(scene, position).is_some() {
        Quat::IDENTITY
    } else {
        super::fixture_layout::rotation(scene, position)
    }
}

pub fn direction(scene: &IndoorManifest, position: Vec3) -> Vec3 {
    rotation(scene, position) * Vec3::NEG_Y
}

pub fn geometry(scene: &IndoorManifest, index: usize, position: Vec3) -> Assembly {
    let mut a = Assembly::default();
    let fitting = Fitting::new(scene, Some(position));
    let p = &fitting.program;
    let s = fitting.size;
    let label = format!("lamp#{index}");
    let housing = fitting.linear.map_or(p.trim, |v| v.housing);
    let trim = if super::super::materials::variants::supports(housing) {
        format!("{label}#finish{}", p.finish)
    } else {
        label.clone()
    };
    fitting.emit(a.part(Surface::Light, &label), position);
    let y = -s.y * 0.5;
    let tf = |v| Transform::from_translation(position + v);
    let inner = 1. - p.border_fraction * 2.;
    match (p.shape, fitting.linear) {
        (FixtureShape::Panel | FixtureShape::Louver, _) => {
            // Four rails leave a real opening. The backing is above the diffuser.
            for axis in [0, 2] {
                for sign in [-1., 1.] {
                    let mut size = s;
                    size[axis] = s[axis] * p.border_fraction;
                    if axis == 2 {
                        size.x *= inner;
                    }
                    let mut c = Vec3::ZERO;
                    c[axis] = sign * (s[axis] - size[axis]) * 0.5;
                    a.part(p.trim, &trim).cuboid(size, 0.002, tf(c));
                }
            }
            if let OpticalInsert::Basket {
                width,
                recess,
                reflector,
            } = fitting.insert
            {
                let basket =
                    optics::Basket::new(position, s * Vec3::new(inner, 1., inner), width, recess);
                let g = a.part(reflector, &label);
                basket.strip(g, 0);
                basket.strip(g, 2);
            }
            a.part(p.trim, &trim).cuboid(
                Vec3::new(s.x * inner, 0.003, s.z * inner),
                0.,
                tf(Vec3::Y * (s.y * 0.5 - 0.0015)),
            );
            if p.shape == FixtureShape::Louver {
                // Cross blades span the short axis even on a Z-oriented housing.
                let along_z = scene.generator_version >= 128 && s.z > s.x;
                let (length, width) = if along_z { (s.z, s.x) } else { (s.x, s.z) };
                let n = (length / p.louver_pitch_m).floor().clamp(2., 20.) as usize;
                for j in 1..n {
                    let along = length * inner * (j as f32 / n as f32 - 0.5);
                    let (x, z, dx, dz) = if along_z {
                        (0., along, width * inner, 0.003)
                    } else {
                        (along, 0., 0.003, width * inner)
                    };
                    a.part(Surface::Chrome, &label).cuboid(
                        Vec3::new(dx, s.y * 0.60, dz),
                        0.0005,
                        tf(Vec3::new(x, y + s.y * 0.34, z)),
                    );
                }
            }
        }
        (FixtureShape::Tube, Some(linear)) => linear.body(&mut a, &label, &trim, position),
        (FixtureShape::Tube, None) => {
            let along = if s.x >= s.z { Vec3::X } else { Vec3::Z };
            let across = Vec3::new(along.z, 0., along.x);
            let length = s.x.max(s.z) * 0.92;
            let radius = (s.x.min(s.z) * 0.09).min(s.y * 0.23);
            a.part(p.trim, &trim)
                .cuboid(s.with_y(s.y * 0.18), 0.002, tf(Vec3::Y * s.y * 0.36));
            for sign in [-1., 1.] {
                let c = position + across * sign * s.x.min(s.z) * 0.22 + Vec3::Y * (y + radius);
                for end in [-1., 1.] {
                    let q = c + along * end * (length * 0.5 + 0.003);
                    a.part(Surface::Ceramic, &label).rod(
                        q - along * 0.004,
                        q + along * 0.004,
                        radius * 1.05,
                    );
                    a.part(p.trim, &trim)
                        .rod(q, q.with_y(position.y + s.y * 0.36), radius * 0.50);
                }
            }
        }
        _ => {
            let (n, pitch, r) = cells(s);
            let along = if s.x >= s.z { Vec3::X } else { Vec3::Z };
            for j in 0..n {
                let c = along * pitch * (j as f32 + 0.5 - n as f32 * 0.5);
                let hole = r * p.opening_fraction;
                if p.shape == FixtureShape::Ring {
                    a.part(p.trim, &trim).lathe(
                        &[
                            (r, y + 0.004),
                            (r, s.y * 0.45),
                            (hole, s.y * 0.45),
                            (hole, y + 0.004),
                        ],
                        32,
                        tf(c),
                    );
                } else {
                    let (inset, throat, rim, reflector) = fitting.reflector(hole);
                    a.part(p.trim, &trim).lathe(
                        &[(hole, y), (r, y), (r, s.y * 0.48), (0., s.y * 0.48)],
                        32,
                        tf(c),
                    );
                    a.part(reflector, &label)
                        .lathe(&[(throat, y + inset), (hole, rim)], 32, tf(c));
                }
                // A carrier connects round arrays instead of floating heads.
                if n > 1 {
                    a.part(p.trim, &trim).rod(
                        position + c + Vec3::Y * s.y * 0.43,
                        position
                            + c
                            + along * if j + 1 == n { -pitch * 0.2 } else { pitch }
                            + Vec3::Y * s.y * 0.43,
                        0.004,
                    );
                }
            }
        }
    }
    // Lay-in housings sit directly on the runners. Their apertures are horizontal.
    if super::ceiling::CeilingGrid::lamp_at(scene, position).is_some() {
        return a;
    }
    let rotation = super::fixture_layout::rotation_for(scene, position, p.shape);
    for g in a.parts.values_mut() {
        aperture::rotate(g, position, rotation);
    }
    let anchors = if let Some(linear) = fitting.linear {
        linear.anchors()
    } else if matches!(
        p.shape,
        FixtureShape::Downlight | FixtureShape::Drum | FixtureShape::Ring
    ) {
        let (n, pitch, r) = cells(s);
        let axis = if s.x >= s.z { Vec3::X } else { Vec3::Z };
        [-1., 1.].map(|sign| axis * sign * ((n - 1) as f32 * pitch * 0.5 + r * 0.86))
    } else {
        [-1., 1.].map(|sign| Vec3::X * sign * s.x * 0.32)
    };
    for offset in anchors {
        let offset = rotation * (offset + Vec3::Y * s.y * 0.44);
        let roof = scene
            .envelope
            .as_ref()
            .and_then(|e| e.mezzanine.as_ref())
            .filter(|m| m.deck.contains(position.xz()) && position.y < m.deck.height)
            .map_or_else(
                || scene.ceiling_height((position + offset).xz()),
                |m| m.deck.height - m.thickness,
            );
        let anchor = position + offset;
        let roof = if let Some(grid) = super::ceiling::CeilingGrid::for_scene(scene).filter(|_| {
            scene.envelope.as_ref().is_some_and(|e| {
                super::super::envelope::polygon::contains(&e.footprint, anchor.xz(), 0.)
            })
        }) {
            grid.mount_height(scene, anchor.xz())
        } else {
            scene
                .ceiling_installation
                .as_ref()
                .map_or(roof, |c| c.attachment_height(anchor, roof))
        };
        a.part(Surface::Chrome, &label).rod(
            position + offset,
            (position + offset).with_y(roof - 0.001),
            0.002,
        );
    }
    a
}

/// Probe extraction needs only the emitting faces. Use the same surface, order
/// and transform as the visible assembly without meshing the pan or suspension.
pub(crate) fn reflection_aperture(scene: &IndoorManifest, position: Vec3) -> (f32, Geometry) {
    let fitting = Fitting::new(scene, Some(position));
    let mut g = Geometry::default();
    fitting.emit(&mut g, position);
    if super::ceiling::CeilingGrid::lamp_at(scene, position).is_none() {
        aperture::rotate(
            &mut g,
            position,
            super::fixture_layout::rotation_for(scene, position, fitting.program.shape),
        );
    }
    (fitting.area(), g)
}
