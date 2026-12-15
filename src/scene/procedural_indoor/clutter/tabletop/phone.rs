//! Handset construction, independent of screen content and finish identity.
//! Dimensions describe the admitted object; details are fitted before meshing.
mod legacy;
mod optics;
mod rear;
use super::*;
use crate::scene::procedural_indoor::geometry::Geometry;
use crate::scene::procedural_indoor::materials::handset;
pub use optics::{FrontCamera, FrontMount, RearFlash};
pub use rear::RearCamera;

pub(crate) const REAR_MODULE_VERSION: u32 = 356;

#[derive(Debug, Clone, serde::Serialize)]
pub struct PhoneProgram {
    pub span: Vec2,
    pub body_height: f32,
    pub roundness: f32,
    pub face_up: bool,
    /// Bare enclosure, protective bumper, or padded back cover.
    pub case: u8,
    pub shell: Surface,
    pub back: Surface,
    pub rim_width: f32,
    pub screen_span: Vec2,
    pub screen_z: f32,
    pub face_height: f32,
    pub front_camera: Option<FrontCamera>,
    #[serde(flatten)]
    pub rear: Option<RearCamera>,
    pub button_z: f32,
    pub button_length: f32,
    pub buttons: usize,
    pub button_side: f32,
}

pub fn parameters(o: &IndoorObject) -> PhoneProgram {
    parameters_at(
        o,
        crate::scene::procedural_indoor::layout::GENERATOR_VERSION,
    )
}

pub(crate) fn parameters_at(o: &IndoorObject, version: u32) -> PhoneProgram {
    let prior = super::parameters(o);
    let s = o.size;
    let mut r = stream(o.seed, 0x50484f4e45534850);
    let mut f = stream(o.finish_seed.unwrap_or(o.seed), 0x50484f4e4546494e);
    let span = s.xz() * Vec2::new(r.random_range(0.90..0.98), r.random_range(0.91..0.98));
    let case = r.random_range(0..3);
    // Leave room for the cover, island and optical rims before constructing
    // anything. The padded cover uses that reserve rather than growing bounds.
    let body_height = s.y
        * (prior
            .case_fraction
            .min(if prior.phone_face_up { 0.93 } else { 0.87 })
            - if case == 2 { 0.04 } else { 0. });
    // Consume the original chassis stream so camera construction cannot move
    // the side buttons or change the visible screen of an archived handset.
    let prior_cluster = legacy::Layout::draw(span, &mut r);
    let rim_width = if case == 0 {
        0.
    } else {
        span.min_element() * r.random_range(0.008..0.017)
    };
    let archived_height = s.y * r.random_range(0.022..0.052);
    let mut p = PhoneProgram {
        span,
        body_height,
        roundness: prior.phone_roundness,
        face_up: prior.phone_face_up,
        case,
        shell: if case == 0 {
            [Surface::Metal, Surface::Chrome, Surface::Plastic][f.random_range(0..3)]
        } else {
            [Surface::Rubber, Surface::Plastic][f.random_range(0..2)]
        },
        back: if case == 2 {
            [Surface::Leather, Surface::FabricAlt][f.random_range(0..2)]
        } else {
            [Surface::Metal, Surface::Plastic][f.random_range(0..2)]
        },
        rim_width,
        screen_span: span
            * Vec2::new(
                (1. - prior.bezel_fraction).min(0.92),
                1. - prior.phone_top_border - prior.phone_bottom_border,
            ),
        screen_z: span.y * (prior.phone_top_border - prior.phone_bottom_border) * 0.5,
        face_height: s.y * if case == 2 { 0.05 } else { 0.025 },
        front_camera: None,
        rear: None,
        button_z: span.y * r.random_range(-0.24..0.06),
        button_length: span.y * r.random_range(0.045..0.095),
        buttons: r.random_range(1..=3),
        button_side: if r.random_bool(0.5) { -1. } else { 1. },
    };
    if p.face_up {
        p.front_camera = Some(FrontCamera::sample(o.seed, &p));
    } else {
        let mut camera = if version >= REAR_MODULE_VERSION {
            RearCamera::sample(o, &p)
        } else {
            prior_cluster.fit(o.seed, &p, archived_height)
        };
        camera.rear_flash = optics::rear_flash(o.seed, &p, &camera);
        p.rear = Some(camera);
    }
    p
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, version: u32) {
    let p = parameters_at(o, version);
    let l = o.kind.class_name();
    let h = p.body_height;
    let half = p.span * 0.5;
    let body = [
        (0., half * 0.98),
        (h * 0.16, half),
        (h * 0.88, half),
        (h, half * 0.98),
    ];
    if let Some(front) = p.front_camera {
        let mut bezel = Geometry::default();
        a.part(p.shell, l)
            .housing_with_top(&mut bezel, &body, p.roundness, Transform::IDENTITY);
        if front.mount == FrontMount::Bezel {
            front.inlay(&mut bezel, a.part(Surface::Ink, handset::LENS));
        }
        a.part(Surface::Ink, handset::COVER).append(bezel);
    } else {
        a.part(p.shell, l)
            .housing(&body, p.roundness, Transform::IDENTITY);
    }
    // Visible cover and body intersect internally; there is no floating glass
    // plane or overlapping exposed top face. UVs are resolved by build_object.
    let face_top = h + p.face_height;
    let (surface, extent, z) = if p.face_up {
        (Surface::PhoneScreen, p.screen_span * 0.5, p.screen_z)
    } else {
        (p.back, half * 0.94, 0.)
    };
    let cover = [(h - p.face_height * 0.2, extent), (face_top, extent)];
    let cover_tf = Transform::from_xyz(0., 0., z);
    if let Some(front) = p.front_camera {
        let mut pixels = Geometry::default();
        a.part(Surface::Ink, handset::COVER).housing_with_top(
            &mut pixels,
            &cover,
            p.roundness,
            cover_tf,
        );
        if front.mount != FrontMount::Bezel {
            front.inlay(&mut pixels, a.part(Surface::Ink, handset::LENS));
        }
        a.part(surface, l).append(pixels);
    } else {
        a.part(surface, l).housing(&cover, p.roundness, cover_tf);
    }
    if p.rim_width > 0. {
        // A real raised protective edge, with an annular underside as well.
        // Solid loft caps would overlap the rear cover and fill the aperture.
        let outer = half * 0.98;
        let inner = outer - Vec2::splat(p.rim_width);
        a.part(p.shell, l).housing_loop(
            &[
                (h - p.face_height * 0.3, outer),
                (face_top + p.face_height * 0.2, outer),
                (face_top + p.face_height * 0.2, inner),
                (h - p.face_height * 0.3, inner),
                (h - p.face_height * 0.3, outer),
            ],
            p.roundness,
            Transform::IDENTITY,
        );
    }
    if let Some(camera) = &p.rear {
        optics::rear(a, &p, camera, l);
    }
    for (side, count) in [(p.button_side, p.buttons), (-p.button_side, 1)] {
        for i in 0..count {
            let z = p.button_z + p.button_length * 1.28 * (i as f32 - (count - 1) as f32 * 0.5);
            // Follow the case section; short buttons cannot float off a rounded corner.
            let x = half.x * (1. - (z / half.y).abs().powf(p.roundness)).powf(1. / p.roundness);
            a.box_part(
                Surface::Metal,
                l,
                Vec3::new(side * (x - o.size.x * 0.003), h * 0.54, z),
                Vec3::new(o.size.x * 0.015, h * 0.20, p.button_length),
                h * 0.04,
            );
        }
    }
    a.box_part(
        Surface::Ink,
        l,
        Vec3::new(0., h * 0.49, half.y - o.size.z * 0.001),
        Vec3::new(p.span.x * 0.16, h * 0.22, o.size.z * 0.004),
        h * 0.06,
    );
}

#[cfg(test)]
mod tests;
