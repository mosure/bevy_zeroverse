//! Wall fixtures with real hollow shades and connected, sampled mounting arms.
//! Construction and emitter queries consume the same dimensioned program.
use super::super::luminaires;
use super::*;

#[derive(Clone, Debug, serde::Serialize)]
pub struct SconceProgram {
    /// The installed pose of the complete product in its reserved wall bay.
    pub mount_rotation: Quat,
    pub mount_translation: Vec3,
    pub product_height: f32,
    pub plate_span: Vec2,
    pub plate_thickness: f32,
    pub plate_round: bool,
    pub arm_style: u8,
    pub arm_radius: f32,
    pub head_bottom: Vec3,
    pub head_span: Vec2,
    pub head_height: f32,
    pub taper: f32,
    pub shade: luminaires::ShadeProgram,
    pub diffuser_radius: f32,
    pub diffuser_thickness: f32,
    pub emitter: Vec3,
}

pub(crate) fn dimensions(r: &mut impl Rng) -> Vec3 {
    let width: f32 = r.random_range(0.12..0.40);
    Vec3::new(
        width,
        r.random_range((width * 0.80).max(0.18)..(width * 2.5).min(0.60)),
        r.random_range((width * 0.42).max(0.08)..width.min(0.25)),
    )
}

pub fn parameters(o: &IndoorObject) -> SconceProgram {
    let mut installation = stream(o.seed, 0x53434f4e41494d53);
    let up = installation.random_bool(0.41);
    let cant = if installation.random_bool(0.48) {
        installation.random_range(-0.31_f32..0.31)
    } else {
        0.
    };
    let rotation = Quat::from_rotation_z(if up { PI + cant } else { cant });
    let (sin, cos) = cant.sin_cos();
    let bay = o.size;
    let fit =
        (bay.x / (cos * bay.x + sin.abs() * bay.y)).min(bay.y / (sin.abs() * bay.x + cos * bay.y));
    let s = Vec3::new(bay.x * fit, bay.y * fit, bay.z);
    let mount =
        Transform::from_translation(Vec3::Y * (bay.y * 0.5) - rotation * (Vec3::Y * (s.y * 0.5)))
            .with_rotation(rotation);
    let mut r = stream(o.seed, 0x53434f4e43454745);
    let mut f = stream(o.finish_seed.unwrap_or(o.seed), 0x53434f4e43454649);
    let mut shade = luminaires::parameters(o.seed);
    shade.finish = if shade.shape == 3 {
        Surface::FabricAlt
    } else {
        [
            Surface::FabricAlt,
            Surface::Metal,
            Surface::Ceramic,
            Surface::WoodEdge,
        ][f.random_range(0..4)]
    };
    shade.trim = [Surface::Chrome, Surface::Metal, Surface::WoodEdge][f.random_range(0..3)];
    let head_span = s.xz() * Vec2::new(r.random_range(0.55..0.94), r.random_range(0.46..0.75));
    let height = s.y * r.random_range(0.25..0.57);
    let bottom = Vec3::new(
        (s.x - head_span.x) * r.random_range(-0.38..0.38),
        (s.y - height) * r.random_range(0.12..0.53),
        s.z * 0.5 - head_span.y * 0.5 - s.z * 0.02,
    );
    let diffuser_thickness = (height * 0.022).min(0.002);
    let radius = head_span.min_element() * r.random_range(0.22..0.35);
    SconceProgram {
        mount_rotation: rotation,
        mount_translation: mount.translation,
        product_height: s.y,
        plate_span: s.xy() * Vec2::new(r.random_range(0.24..0.64), r.random_range(0.34..0.79)),
        plate_thickness: s.z * r.random_range(0.045..0.11),
        plate_round: r.random_bool(0.45),
        arm_style: r.random_range(0..3),
        arm_radius: (s.min_element() * r.random_range(0.028..0.046)).min(0.009),
        head_bottom: bottom,
        head_span,
        head_height: height,
        taper: r.random_range(0.48..0.98),
        shade,
        diffuser_radius: radius,
        diffuser_thickness,
        // Offset along the installed optical axis, beyond the diffuser.
        emitter: mount.transform_point(bottom - Vec3::Y * 0.002),
    }
}

pub(crate) const FITTED: u32 = 468;

mod fixture;
pub(crate) use fixture::Fitting;
mod legacy;
mod optic;

pub(crate) fn metadata(o: &IndoorObject) -> serde_json::Value {
    let p = parameters(o);
    let mut value = serde_json::json!(p);
    value["fitting"] = serde_json::json!(Fitting::new(o, &p));
    value["emitting_area_m2"] = serde_json::json!(p.emitting_area_m2());
    value
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, version: u32) {
    if version < FITTED {
        return legacy::build(a, o);
    }
    let p = parameters(o);
    Fitting::new(o, &p).build(a, o, &p);
}

#[cfg(test)]
mod tests;
