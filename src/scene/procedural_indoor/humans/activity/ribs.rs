//! Chest-local thickness of the fitted clothing. Use the same low-resolution
//! profile for seated gestures and for knees during a lowering motion.
use super::*;

const COLUMNS: usize = 7;
const ROWS: usize = 5;

pub(super) struct Ribs {
    /// Front and back of the clothed torso at each chest-local XY cell.
    depth: [(f32, f32); COLUMNS * ROWS],
    cells_per_metre: Vec2,
    pub(super) bounds: (Vec3, Vec3),
}

impl Ribs {
    pub(super) fn fit(body: &HumanAssembly, j: &[Vec3], chest: Quat) -> Self {
        let width = j[5].distance(j[9]);
        let height = j[2].distance(j[0]);
        let local = chest.inverse();
        let (bottom, top) = (0.425 * height, 0.98 * height);
        let half_width = 0.385 * width;
        let margin = 0.006;
        let left = -half_width - margin;
        let base = bottom - margin;
        let cells_per_metre = Vec2::new(
            COLUMNS as f32 / (-2. * left),
            ROWS as f32 / (top + margin - base),
        );
        let padding = cells_per_metre * margin;
        let last = UVec2::new(COLUMNS as u32 - 1, ROWS as u32 - 1);
        let mut depth = [(f32::INFINITY, f32::NEG_INFINITY); COLUMNS * ROWS];
        for surface in [HumanSurface::Shirt, HumanSurface::Top, HumanSurface::Skin] {
            let Some(part) = body.parts.get(&surface) else {
                continue;
            };
            let bindings = body
                .activity_skin
                .as_ref()
                .map(|skin| (&skin.parts[&surface], &skin.palette));
            for (v_index, &v) in part.positions.iter().enumerate().step_by(3) {
                let p = local * (Vec3::from(v) - j[0]);
                if p.x.abs() > -left
                    || !(base..=top + margin).contains(&p.y)
                    || p.z.abs() > 0.75 * width
                {
                    continue;
                }
                if bindings.is_some_and(|(indices, palette)| {
                    palette[indices[v_index] as usize].bones[0] > 3
                }) {
                    continue;
                }
                let xy = (p.xy() - Vec2::new(left, base)) * cells_per_metre;
                // Tissue and cloth near a cell edge contribute to both neighbours.
                let low = (xy - padding).max(Vec2::ZERO).as_uvec2().min(last);
                let high = (xy + padding).as_uvec2().min(last);
                for row in low.y..=high.y {
                    for col in low.x..=high.x {
                        let (front, back) = &mut depth[row as usize * COLUMNS + col as usize];
                        *front = front.min(p.z);
                        *back = back.max(p.z);
                    }
                }
            }
        }
        let mut bounds = (
            Vec3::new(left, base, f32::INFINITY),
            Vec3::new(-left, top + margin, f32::NEG_INFINITY),
        );
        for (front, back) in &mut depth {
            if *back - *front < 0.15 * width {
                *front = front.min(-0.42 * width);
                *back = back.max(0.35 * width);
            }
            *front -= margin;
            *back += margin;
            bounds.0.z = bounds.0.z.min(*front);
            bounds.1.z = bounds.1.z.max(*back);
        }
        Self {
            depth,
            bounds,
            cells_per_metre,
        }
    }

    fn range(&self, p: Vec3) -> Option<(f32, f32)> {
        if p.cmplt(self.bounds.0).any() || p.cmpgt(self.bounds.1).any() {
            return None;
        }
        let xy = (p.xy() - self.bounds.0.xy()) * self.cells_per_metre;
        let cell = (xy.y as usize).min(ROWS - 1) * COLUMNS + (xy.x as usize).min(COLUMNS - 1);
        Some(self.depth[cell])
    }

    pub(super) fn contains(&self, p: Vec3) -> bool {
        self.range(p)
            .is_some_and(|(front, back)| (front..=back).contains(&p.z))
    }

    pub(super) fn depth(&self, p: Vec3) -> f32 {
        self.range(p)
            .map_or(0., |(front, back)| (p.z - front).min(back - p.z).max(0.))
    }
}
