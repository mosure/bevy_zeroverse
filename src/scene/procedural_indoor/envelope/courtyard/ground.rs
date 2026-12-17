//! Flush garden fields share the slab datum. Each piece of paving or ground
//! owns its top face, including where a path passes through a lawn.
use super::*;
use crate::scene::procedural_indoor::{
    layout::{IndoorManifest, ObjectKind},
    materials::exterior::ground::Cover,
    objects::tables::{bistro, garden},
};

mod outline;
mod patches;
use outline::Outline;
pub(crate) use outline::OutlineKind;

pub(crate) struct GardenField {
    outline: Outline,
    pub(crate) cover: Cover,
    field: Rect,
    margin: f32,
    through: bool,
}

fn outside(whole: Rect, cut: Rect, mut emit: impl FnMut(Rect)) {
    for (min, max) in [
        (whole.min, Vec2::new(cut.min.x, whole.max.y)),
        (Vec2::new(cut.max.x, whole.min.y), whole.max),
        (
            Vec2::new(cut.min.x, whole.min.y),
            Vec2::new(cut.max.x, cut.min.y),
        ),
        (
            Vec2::new(cut.min.x, cut.max.y),
            Vec2::new(cut.max.x, whole.max.y),
        ),
    ] {
        if min.cmplt(max).all() {
            emit(Rect { min, max });
        }
    }
}

impl GardenField {
    pub(crate) fn sample(scene: &IndoorManifest, roof: &CourtyardRoof) -> Option<Self> {
        if scene.generator_version < TERRACE_VERSION || scene.functional_programs().is_empty() {
            return None;
        }
        let mut r = stream(scene.seed, u64::from_le_bytes(*b"CourtSod"));
        let cover = match r.random_range(0..100) {
            0..27 => return None,
            27..55 => Cover::Lawn,
            55..66 => Cover::DryGrass,
            66..83 => Cover::Gravel,
            83..92 => Cover::Brick,
            _ => Cover::PaleStone,
        };
        let opening = roof.max - roof.min;
        let extent = opening * Vec2::new(r.random_range(0.57..0.96), r.random_range(0.61..0.97));
        let min = roof.min + (opening - extent) * Vec2::new(r.random(), r.random());
        let field = Rect {
            min,
            max: min + extent,
        };
        Some(Self {
            cover,
            outline: Outline::sample(scene, field, cover),
            field,
            margin: r.random_range(0.13..0.31),
            through: r.random_bool(0.52),
        })
    }

    pub(crate) fn outline_kind(&self) -> OutlineKind {
        self.outline.kind
    }

    pub(crate) fn tiles(&self, scene: &IndoorManifest, mut emit: impl FnMut([Vec2; 4], bool)) {
        let mut fields = Vec::new();
        self.partition(scene, |piece, field| {
            if field && scene.generator_version >= OPEN_EDGE_VERSION {
                fields.push(piece);
            } else {
                emit(piece, field);
            }
        });
        patches::finish(fields, self.cover, emit);
    }

    fn partition(&self, scene: &IndoorManifest, mut emit: impl FnMut([Vec2; 4], bool)) {
        self.cells(scene, |rect, is_field| {
            if is_field {
                self.outline
                    .partition(rect, scene.generator_version >= 467, &mut emit);
            } else {
                emit(outline::corners(rect), false);
            }
        });
    }

    fn cells(&self, scene: &IndoorManifest, mut emit: impl FnMut(Rect, bool)) {
        let lot = Rect::from_center_size(Vec2::ZERO, scene.room_size.xz());
        outside(lot, self.field, |p| emit(p, false));
        // A brick or flagstone inset is itself a level wearing course.
        // Cutting the base paving back in around every table left sharp,
        // chair-shaped notches in an otherwise continuous hard surface.
        if scene.generator_version >= OPEN_EDGE_VERSION && self.cover.is_paving() {
            emit(self.field, true);
            return;
        }
        let mut field = vec![self.field];
        let mut next = Vec::new();
        let mut pave = |cut: Rect| {
            for part in field.drain(..) {
                let shared = part.intersect(cut);
                if shared.is_empty() {
                    next.push(part);
                } else {
                    emit(shared, false);
                    outside(part, shared, |p| next.push(p));
                }
            }
            std::mem::swap(&mut field, &mut next);
        };
        let program = &scene.functional_programs()[0];
        for (i, path) in program.reservations.iter().enumerate() {
            let mut clear = Rect::from_corners(path.min, path.max).inflate(self.margin);
            // The third entrance segment follows the actual gap between posts.
            if i == 2 && self.through {
                clear.min.y = lot.min.y;
            }
            pave(clear);
        }
        let members = || {
            program
                .members
                .iter()
                .filter_map(|&id| scene.objects.get(id))
        };
        for table in members().filter(|o| {
            (o.kind == ObjectKind::Table && o.variant == garden::VARIANT)
                || bistro::applies(o)
                || garden::low_table(o)
        }) {
            let (lo, hi) = table.bounds();
            let mut pad = Rect::from_corners(lo.xz(), hi.xz());
            for bench in members().filter(|o| {
                matches!(o.kind, ObjectKind::Bench | ObjectKind::Chair)
                    && o.interaction_target == Some(table.id)
            }) {
                let (lo, hi) = bench.bounds();
                pad = pad.union(Rect::from_corners(lo.xz(), hi.xz()));
            }
            pave(pad.inflate(self.margin));
        }
        for part in field {
            emit(part, true);
        }
    }
}
