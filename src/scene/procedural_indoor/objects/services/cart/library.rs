//! Inclined library return shelves. Titles bear on both faces of an L-shaped
//! tray. The sorting surface and caster envelope belong to the common cart.
use super::*;
use crate::scene::procedural_indoor::materials::{coated_stock, variants};
use crate::scene::procedural_indoor::objects::storage::library_stack::{Book, Cell};

pub(crate) const INTRODUCED: u32 = 362;

/// Keep the staff side consistent across tiers and cheap to query during placement.
pub(crate) fn staff_faces_positive_z(o: &IndoorObject) -> bool {
    o.seed & (1 << 44) != 0
}

pub(crate) fn dimensions(seed: u64) -> Vec3 {
    let mut r = stream(seed, u64::from_le_bytes(*b"BookCart"));
    let depth = if r.random_bool(0.52) {
        r.random_range(0.49..0.59)
    } else {
        r.random_range(0.33..0.42)
    };
    Vec3::new(
        r.random_range(0.72..1.04),
        r.random_range(0.79..1.04),
        depth,
    )
}

pub(super) fn fit_tiers(o: &IndoorObject, p: &mut CartProgram) {
    let mut r = stream(o.seed, u64::from_le_bytes(*b"BookTier"));
    let bottom = p.shelf_tops[0];
    p.shelf_tops.truncate(1);
    if o.size.y - bottom > 0.64 && r.random_bool(0.68) {
        p.shelf_tops
            .push(bottom + (o.size.y - bottom) * r.random_range(0.46..0.54));
    }
    p.shelf_tops.push(o.size.y);
    p.handles = p.handles.max(1);
    let mut finish = stream(
        o.finish_seed.unwrap_or(o.seed),
        u64::from_le_bytes(*b"BookTrim"),
    );
    p.frame = if finish.random_bool(0.18) {
        Surface::Wood
    } else {
        Surface::Metal
    };
    p.trays = if p.frame == Surface::Wood || finish.random_bool(0.26) {
        Surface::Wood
    } else {
        Surface::Metal
    };
}

/// One factory batch for the frame and decks. The wheel hardware keeps its own finish.
pub(super) fn finish_label(o: &IndoorObject, surface: Surface) -> String {
    let finish = variants::slot(o.finish_seed.unwrap_or(o.seed));
    let slot = coated_stock::slot(surface, finish).unwrap_or(finish);
    format!("mobile_cart#finish{slot}")
}

pub(crate) struct BookShelf {
    pub pitch_deg: f32,
    pub faces: u8,
    floor: f32,
    height: f32,
    run: f32,
    heel: f32,
    width: f32,
    stock_width: f32,
    thickness: f32,
    back: f32,
    first_side: f32,
    seed: u64,
    level: usize,
    fill: f32,
}

impl BookShelf {
    pub(crate) fn new(o: &IndoorObject, p: &CartProgram, level: usize) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"BookRack"));
        let pitch_deg: f32 = r.random_range(6.0..15.0);
        let angle = pitch_deg.to_radians();
        let (sin, cos) = angle.sin_cos();
        let faces = if o.size.z >= 0.46 { 2 } else { 1 };
        let first_side = if staff_faces_positive_z(o) { 1. } else { -1. };
        let half_depth = o.size.z * 0.5;
        let floor = p.shelf_tops[level];
        let gap = p.shelf_tops[level + 1] - p.thickness - floor;
        // Reserve headroom even at the raised outside edge. A double shelf
        // leaves enough space at its center for the two inward-leaning rows.
        let height = (gap - o.size.z / f32::from(faces) * angle.tan() - 0.022).clamp(0., 0.36);
        let thickness = p.thickness.min(0.012);
        let heel = height * sin + thickness + 0.006 - if faces == 1 { half_depth } else { 0. };
        let run = ((half_depth - 0.008 - heel) / cos).max(0.);
        Self {
            pitch_deg,
            faces,
            floor,
            height,
            run,
            heel,
            first_side,
            thickness,
            back: height * r.random_range(0.55..0.76),
            width: o.size.x * 0.98,
            stock_width: (o.size.x * p.post_span.x - p.post_radius - 0.012) * 2.,
            seed: o.seed,
            level,
            fill: r.random_range(0.38..0.95),
        }
    }

    fn transform(&self, face: u8) -> Transform {
        let side = if face == 0 {
            self.first_side
        } else {
            -self.first_side
        };
        let heading = if side < 0. {
            Quat::from_rotation_y(PI)
        } else {
            Quat::IDENTITY
        };
        Transform::from_xyz(0., self.floor, side * self.heel)
            .with_rotation(heading * Quat::from_rotation_x(-self.pitch_deg.to_radians()))
    }

    pub(super) fn frame(&self, a: &mut Assembly, trays: Surface, label: &str) {
        let mesh = a.part(trays, label);
        for face in 0..self.faces {
            let tf = self.transform(face);
            // The two strips meet edge-to-edge. The long pan passes through
            // the uprights at its outside ends, leaving clear space between posts.
            let t = self.thickness;
            mesh.cuboid(
                Vec3::new(self.width, t, self.run),
                0.0012,
                tf * Transform::from_xyz(0., -0.5 * t, 0.5 * self.run),
            );
            mesh.cuboid(
                Vec3::new(self.width, self.back + t, t),
                0.0012,
                tf * Transform::from_xyz(0., 0.5 * (self.back - t), -0.5 * t),
            );
        }
    }

    pub(crate) fn books(&self, version: u32, mut emit: impl FnMut(Book)) {
        for face in 0..self.faces {
            let index = 2 * self.level as u64 + u64::from(face);
            if stream(self.seed, u64::from_le_bytes(*b"BookLoad") + index).random_bool(0.17) {
                continue;
            }
            let tf = self.transform(face);
            let bay = Cell {
                left: -0.5 * self.stock_width,
                width: self.stock_width,
                floor: 0.,
                height: self.height,
                depth: self.run,
                outer: self.run,
                side: 1,
                // Returned titles arrive out of catalog order. An occasional
                // matching pair still occurs without filling the cart with a series.
                next_edition_probability: 0.91,
            };
            bay.books(self.seed, index, self.fill, version, |mut book| {
                // Gravity registers the fore edge against the back of the tray.
                // Deeper books consequently project farther toward the aisle.
                book.tf.translation.z = book.size.z * 0.5;
                book.tf = tf * book.tf;
                emit(book);
            });
        }
    }
}

#[cfg(test)]
mod tests;
