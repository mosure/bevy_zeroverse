//! Dining terraces share parcel and paving coordinates with planted patios.
//! Select a use only when the furniture and its approach fit the actual lot.
use super::*;
use crate::scene::procedural_indoor::{
    envelope::courtyard::{OPEN_EDGE_VERSION, TERRACE_VERSION},
    materials::exterior,
    objects::{build_object_at_version, tables::garden},
};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

mod cafe;
mod edge;
mod service;
pub(super) use edge::Divider;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod optical;
#[cfg(test)]
mod tests;

pub(super) struct Dining {
    local_center: Vec2,
    angle: f32,
    furniture: Furniture,
    /// Includes chair backs, entrance, and canvas overhang in parcel coordinates.
    reserved: Rect,
}

enum Furniture {
    Picnic { top: Vec3, seat: Vec3, offset: f32 },
    Cafe(cafe::Setting),
}

impl Dining {
    pub(super) fn fit(p: &Parcel, version: u32) -> Option<Self> {
        if p.kind != 2 || version < TERRACE_VERSION {
            return None;
        }
        Self::place(p, version)
    }

    /// The supplied footprint is the free bay *inside* the pergola, in the
    /// same coordinate system as the finished deck. Keep the opening to the
    /// sides or the front, away from the screen on the back beam.
    pub(super) fn sheltered(bay: &Parcel, version: u32) -> Option<Self> {
        debug_assert_eq!(bay.kind, 3);
        Self::place(bay, version)
    }

    fn place(p: &Parcel, version: u32) -> Option<Self> {
        let mut r = stream(p.seed, u64::from_le_bytes(*b"PatioUse"));
        let use_draw = r.random_range(0..100);
        if use_draw < 40 {
            return None;
        }
        let along = if p.size.x >= p.size.y { 0. } else { FRAC_PI_2 };
        let covered = p.kind == 3;
        let twist = r.random_range(-0.19..0.19);
        let reverse = (!covered || along == 0.) && r.random_bool(0.5);
        let angle = along + twist + if reverse { PI } else { 0. };
        let (furniture, bounds) = if use_draw < 69 {
            let top = Vec3::new(
                r.random_range(1.38..2.52),
                r.random_range(0.724..0.793),
                r.random_range(0.69..0.93),
            );
            let seat = Vec3::new(
                top.x * r.random_range(0.74..0.98),
                r.random_range(0.425..0.478),
                r.random_range(0.32..0.43),
            );
            let offset = 0.5 * (top.z + seat.z) + r.random_range(0.15..0.30);
            let width = offset + 0.5 * seat.z + 0.09;
            // One end admits a standing diner or a movable seat.
            let bounds = Rect::from_corners(
                Vec2::new(-top.x * 0.5 - 0.72, -width),
                Vec2::new(top.x * 0.5 + 0.07, width),
            );
            (Furniture::Picnic { top, seat, offset }, bounds)
        } else {
            let setting = cafe::Setting::sample(&mut r, p, version);
            let radius = setting.clear_radius();
            (
                Furniture::Cafe(setting),
                Rect::from_center_half_size(Vec2::ZERO, Vec2::splat(radius)),
            )
        };
        // Transform the reserved rectangle, including its asymmetric approach.
        // Keep the seed's preferred oblique alignment when it fits. A narrow
        // deck can instead use the long axis without shrinking the furniture.
        for angle in [angle, along] {
            let (s, c) = angle.sin_cos();
            let x = Vec2::new(c, -s);
            let z = Vec2::new(s, c);
            let half = bounds.half_size();
            let extent = if matches!(furniture, Furniture::Cafe(_)) {
                half // the café reservation is a disk
            } else {
                x.abs() * half.x + z.abs() * half.y
            };
            let slack = p.size * 0.5 - 0.065 - extent;
            if slack.min_element() < 0. {
                continue;
            }
            let offset =
                slack * Vec2::new(r.random_range(-0.96..0.96), r.random_range(-0.96..0.96));
            let center = bounds.center();
            return Some(Self {
                local_center: offset - x * center.x - z * center.y,
                angle,
                furniture,
                reserved: Rect::from_center_half_size(offset, extent),
            });
        }
        None
    }

    pub(super) fn border(&self, p: &Parcel, scene: &IndoorManifest) -> Vec<IndoorObject> {
        if scene.generator_version < OPEN_EDGE_VERSION {
            return Vec::new();
        }
        let reserved = self.with_access(p);
        let plants = planting::terrace(p, scene.seed, reserved);
        if ground::patio_bed(p, &plants, scene.generator_version)
            .is_some_and(|bed| !bed.inflate(0.08).intersect(reserved).is_empty())
        {
            return Vec::new();
        }
        plants
    }

    fn transform(&self, p: &Parcel) -> Transform {
        Transform::from_translation(
            ground::Frame::new(p.center, p.yaw).point(self.local_center, ground::PATIO),
        )
        .with_rotation(Quat::from_rotation_y(p.yaw + self.angle))
    }

    pub(super) fn build(&self, a: &mut Assembly, p: &Parcel, version: u32) {
        let tf = self.transform(p);
        match &self.furniture {
            Furniture::Picnic { top, seat, offset } => {
                let mut r = stream(p.seed, u64::from_le_bytes(*b"PatioCut"));
                for (kind, size, z, yaw) in [
                    (ObjectKind::Table, *top, 0., 0.),
                    (ObjectKind::Bench, *seat, -*offset, 0.),
                    (ObjectKind::Bench, *seat, *offset, PI),
                ] {
                    let object = IndoorObject {
                        kind,
                        size,
                        seed: r.random(),
                        finish_seed: Some(p.seed),
                        variant: garden::VARIANT,
                        id: 0,
                        position: Vec3::ZERO,
                        yaw: 0.,
                        solid: true,
                        neighbor: true,
                        support: None,
                        interaction_target: None,
                        cable_path: None,
                        cable_target: None,
                        cable_target_socket: None,
                    };
                    let parts = build_object_at_version(&object, None, version);
                    for ((surface, _), g) in parts.parts {
                        let stock = match surface {
                            Surface::Wood => Surface::WoodEdge,
                            other => other,
                        };
                        a.part(stock, &exterior::label(stock, kind.class_name(), p.seed))
                            .append_rigid(
                                &g,
                                tf.rotation * Quat::from_rotation_y(yaw),
                                tf.transform_point(Vec3::Z * z),
                            );
                    }
                }
            }
            Furniture::Cafe(setting) => setting.build(a, p.seed, tf),
        }
    }

    pub(super) fn measure(&self, out: &mut Vec<(&'static str, f32)>) {
        let (benches, seats, shade) = match &self.furniture {
            Furniture::Picnic { .. } => (2., 0., None),
            Furniture::Cafe(cafe) => {
                cafe.measure(out);
                (0., cafe.seats.len() as f32, cafe.shade.as_ref())
            }
        };
        out.extend([
            ("exterior_patio_dining_tables", 1.),
            ("exterior_courtyard_benches", benches),
            ("exterior_patio_cafe_seats", seats),
            ("exterior_patio_parasols", u8::from(shade.is_some()) as f32),
        ]);
        if let Some(shade) = shade {
            out.push(("exterior_patio_parasol_span_m", 2. * shade.radius));
        }
    }
}
