//! Exhibition panels carry work on both faces. Keep fittings below the
//! board and use the same physical paper rectangles for the mesh and atlas.
use super::*;
use crate::scene::procedural_indoor::{
    materials::{art::sheets, composition::Composition},
    objects::public::supports,
};

const VERSION: u32 = 498;

struct Panel {
    width: f32,
    height: f32,
    offset: f32,
    bottom: f32,
    thickness: f32,
}

impl Panel {
    fn fit(o: &IndoorObject, p: &SignageProgram) -> Self {
        let width = o.size.x * p.width_fraction;
        let bottom = o.size.y * p.panel_bottom;
        Self {
            width,
            height: o.size.y * (1. - p.top_gap) - bottom,
            thickness: o.size.z * 0.06,
            offset: (o.size.x - width) * p.horizontal_offset,
            bottom,
        }
    }

    fn backing(o: &IndoorObject, version: u32) -> Surface {
        if version < VERSION {
            return Surface::Plastic;
        }
        let mut r = stream(
            o.finish_seed.unwrap_or(o.seed),
            u64::from_le_bytes(*b"ArtLiner"),
        );
        match r.random_range(0..12) {
            0..=2 => Surface::Plastic,
            3..=5 => Surface::Fabric,
            6..=7 => Surface::Wood,
            8 => Surface::Accent,
            _ => Surface::Paint,
        }
    }

    fn support(&self, a: &mut Assembly, o: &IndoorObject, p: &SignageProgram, version: u32) {
        let label = o.kind.class_name();
        if matches!(p.support, 0 | 3) {
            if version < VERSION {
                supports::build(
                    a,
                    o,
                    &p.base,
                    p.finish,
                    Vec3::new(
                        self.offset,
                        self.bottom + self.height * 0.20,
                        -self.thickness,
                    ),
                );
                return;
            }
            // The old post extended up the rear face, where there can be
            // another picture. Seat the board on a short saddle instead.
            let foot = (o.size.y * p.base.base_fraction).min(0.045);
            let span = o.size.x.min(o.size.z);
            let mut base = p.base.clone();
            let h = (span * base.stem_fraction * 2.4).min((self.bottom - foot) * 0.52);
            base.stem_fraction = base.stem_fraction.min(0.4 * h / span);
            let top = Vec3::new(self.offset, self.bottom - 0.5 * h, 0.);
            supports::build(a, o, &base, p.finish, top);
            let depth = (self.thickness * 1.55).max(h * 1.22);
            let width = self.width * if p.support == 0 { 0.54 } else { 0.93 };
            a.box_part(p.finish, label, top, Vec3::new(width, h, depth), 0.003);
        } else {
            let spacing = self.width * p.foot_width;
            for sign in [-1., 1.] {
                let x = self.offset + sign * spacing * 0.5;
                let y = o.size.y * 0.018;
                if p.support == 4 {
                    let radius = (o.size.z * 0.36).min(o.size.x * 0.5 - x.abs() - 0.002);
                    // The round feet should stay separate even on narrow panels.
                    let radius = if version >= VERSION {
                        radius.min(spacing * 0.46)
                    } else {
                        radius
                    };
                    a.part(p.finish, label)
                        .cylinder(radius, y * 2., Transform::from_xyz(x, y, 0.));
                } else {
                    a.box_part(
                        p.finish,
                        label,
                        Vec3::new(x, y, 0.),
                        Vec3::new(o.size.x.min(o.size.z) * 0.07, y * 2., o.size.z * 0.94),
                        0.004,
                    );
                }
                a.part(p.finish, label).rod(
                    Vec3::new(x, y * 2., 0.),
                    Vec3::new(x, self.bottom + self.height * 0.12, 0.),
                    o.size.x.min(o.size.z) * 0.018,
                );
            }
        }
    }

    fn layout(&self, seed: u64, p: &SignageProgram, version: u32) -> Composition {
        let [left, right, lower, upper] = p.margins;
        let area = [left, lower, 1. - left - right, 1. - lower - upper];
        if version < VERSION {
            return Composition::scattered(seed, p.artwork_count, area);
        }
        // Opposite sides of an island can present different editions.
        // Pinups keep their open spacing. Larger pieces share margins, with
        // pairs more often divided along the longer physical dimension.
        let mut r = stream(seed, u64::from_le_bytes(*b"PinWalls"));
        let count = match r.random_range(0..100) {
            0..=31 => return Composition::scattered(seed, p.artwork_count, area),
            32..=53 => 1,
            54..=71 => 2.min(p.artwork_count),
            _ => p.artwork_count,
        };
        let width = area[2] * self.width;
        let height = area[3] * self.height;
        let vertical = (0.5 + 0.92 * (width - height) / (width + height)).clamp(0.04, 0.96);
        let mut arrangement = Composition::sample(seed, count, area, vertical);
        if arrangement
            .regions
            .iter()
            .any(|v| v.bounds[2] * self.width < 0.13 || v.bounds[3] * self.height < 0.13)
        {
            // On a narrow panel a single print is preferable to tiny slivers.
            arrangement.regions.truncate(1);
            arrangement.regions[0].bounds = area;
        }
        for region in &mut arrangement.regions {
            let [x, y, w, h] = region.bounds;
            // Leave breathing room around each image and limit the aspect
            // of frames that fall in a slender strip on the last split.
            let trim = r.random_range(0.80..0.99);
            let w1 = (w * trim).min(3.6 * h * trim * self.height / self.width);
            let h1 = (h * trim).min(3.6 * w * trim * self.width / self.height);
            region.bounds = [x + (w - w1) * 0.5, y + (h - h1) * 0.5, w1, h1];
        }
        arrangement
    }
}

pub(in super::super) fn exhibition(a: &mut Assembly, o: &IndoorObject, version: u32) {
    let p = parameters(o);
    let face = Panel::fit(o, &p);
    face.support(a, o, &p, version);
    a.box_part(
        Panel::backing(o, version),
        o.kind.class_name(),
        Vec3::new(face.offset, face.bottom + face.height * 0.5, 0.),
        Vec3::new(face.width, face.height, face.thickness),
        0.004,
    );
    exhibition_prints(o, &p, version, |child, slot, at| {
        let mut picture = Assembly::default();
        super::super::super::wall_panel(&mut picture, child);
        picture.parts = picture
            .parts
            .into_iter()
            .map(|((surface, label), g)| {
                let label = if surface == Surface::Art {
                    format!("{label}#finish{slot}")
                } else {
                    label
                };
                ((surface, label), g)
            })
            .collect();
        append_at(a, picture, at);
    });
}

/// Geometry and print registration use the same paper rectangles and plates.
pub(crate) fn exhibition_prints(
    o: &IndoorObject,
    p: &SignageProgram,
    version: u32,
    mut place: impl FnMut(&IndoorObject, usize, Transform),
) {
    let panel = Panel::fit(o, p);
    let Panel {
        width,
        bottom,
        height,
        offset,
        thickness,
    } = panel;
    let mut slots = sheets::PanelPrints::new(o, version);
    for (side_id, side) in [-1., 1.].into_iter().enumerate() {
        let seed = o.seed.wrapping_add(side_id as u64 * 9103);
        let layout = panel.layout(seed, p, version);
        for region in layout.regions {
            let [x, y, w, h] = region.bounds;
            let mut child = o.clone();
            child.kind = ObjectKind::WallArt;
            child.size = Vec3::new(width * w, height * h, 0.024_f32.min(o.size.z * 0.06));
            child.variant = (region.seed % 6) as u32;
            child.seed = region.seed;
            child.position = Vec3::ZERO;
            let slot = slots.assign(&child);
            place(
                &child,
                slot,
                Transform::from_xyz(
                    offset + (x + w * 0.5 - 0.5) * width,
                    bottom + y * height,
                    side * (thickness * 0.5 + child.size.z * 0.5 + 0.0006),
                )
                .with_rotation(Quat::from_rotation_y(if side > 0. {
                    0.
                } else {
                    PI
                })),
            );
        }
    }
}

#[cfg(test)]
mod tests;
