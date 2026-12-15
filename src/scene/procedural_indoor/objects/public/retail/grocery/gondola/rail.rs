//! Keep price cards on the face which actually carries the stock. Consecutive
//! copies in the same product run share one card, including side-by-side cans.
use super::*;
use crate::scene::procedural_indoor::{geometry::Geometry, materials::package_print::tickets};
use stock::{Facing, Placement};

// A clipped-in price holder projects 3 mm, within the original shelf envelope.
// Packages stop at least 8 mm short of the edge. They keep full support.
pub(super) const HOLDER: f32 = 0.003;

struct Run {
    row: usize,
    last: usize,
    lot: usize,
    surface: Surface,
    min: f32,
    max: f32,
}

pub(super) struct Rail<'a> {
    mesh: &'a mut Geometry,
    run: Option<Run>,
    height: f32,
    aspect: f32,
    anchor: f32,
}

impl<'a> Rail<'a> {
    pub(super) fn new(rack: &Gondola, a: &'a mut Assembly) -> Self {
        let mut r = stream(rack.seed, u64::from_le_bytes(*b"TagMount"));
        let mesh = a.part(Surface::Paper, tickets::LABEL);
        mesh.reserve_first_quads(rack.row_count() * 3);
        Self {
            mesh,
            run: None,
            height: (rack.thickness + rack.lip - 0.003).min(r.random_range(0.031..0.044)),
            aspect: r.random_range(1.95..2.55),
            anchor: r.random_range(0.18..0.82),
        }
    }

    pub(super) fn item(&mut self, rack: &Gondola, p: &Placement) {
        if p.facing == Facing::Behind {
            return;
        }
        let (sku, size) = rack.products[p.sku];
        let surface = sku.pack.face().0;
        let min = p.base.x - size.x * 0.5;
        let max = p.base.x + size.x * 0.5;
        if let Some(run) = self.run.as_mut() {
            if run.row == p.row
                && run.lot == sku.lot
                && run.surface == surface
                && run.last.abs_diff(p.slot) <= 1
            {
                run.last = p.slot;
                run.min = run.min.min(min);
                run.max = run.max.max(max);
                return;
            }
            self.finish(rack);
        }
        self.run = Some(Run {
            row: p.row,
            last: p.slot,
            lot: sku.lot,
            surface,
            min,
            max,
        });
    }

    pub(super) fn finish(&mut self, rack: &Gondola) {
        let Some(run) = self.run.take() else { return };
        let (level, positive) = rack.face(run.row);
        let deck = rack.decks[level];
        let sign = if positive { 1. } else { -1. };
        let width = (self.height * self.aspect).min(run.max - run.min);
        let h = self.height.min(width / 1.85);
        let center = Vec3::new(
            run.min + width * 0.5 + (run.max - run.min - width) * self.anchor,
            deck.top - (rack.thickness + rack.lip) * 0.5,
            sign * (rack.root_z + deck.projection),
        );
        let x = Vec3::X * (width * 0.5 * sign);
        let y = Vec3::Y * (h * 0.5);
        self.mesh.vertex_quad(
            [
                center - x - y,
                center + x - y,
                center + x + y,
                center - x + y,
            ],
            [Vec3::Z * sign; 4],
            tickets::chart(run.surface, run.lot),
        );
    }
}
