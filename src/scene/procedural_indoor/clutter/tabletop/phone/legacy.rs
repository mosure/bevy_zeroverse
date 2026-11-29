//! Four historical camera layouts. Their draws share a stream with the enclosure controls.
use super::{rear::RearMount, *};

pub(super) struct Layout {
    camera_layout: u8,
    island_span: Vec2,
    center: Vec2,
    island_roundness: f32,
    lens_count: usize,
    radius_fraction: f32,
}

impl Layout {
    pub fn draw(span: Vec2, r: &mut impl Rng) -> Self {
        let camera_layout = r.random_range(0..4);
        let (island_span, center, island_roundness) = match camera_layout {
            0 => (
                span * Vec2::new(r.random_range(0.32..0.44), r.random_range(0.18..0.25)),
                Vec2::new(-span.x * 0.18, -span.y * 0.25),
                r.random_range(3.0..8.0),
            ),
            1 => (
                span * Vec2::new(r.random_range(0.73..0.89), r.random_range(0.12..0.18)),
                Vec2::new(0., -span.y * r.random_range(0.26..0.34)),
                r.random_range(4.0..12.0),
            ),
            2 => {
                let d = span.x * r.random_range(0.52..0.72);
                (Vec2::splat(d), Vec2::new(0., -span.y * 0.25), 2.)
            }
            _ => (
                span * Vec2::new(r.random_range(0.19..0.28), r.random_range(0.24..0.34)),
                Vec2::new(-span.x * 0.25, -span.y * 0.22),
                r.random_range(2.0..4.0),
            ),
        };
        Self {
            camera_layout,
            island_span,
            center,
            island_roundness,
            lens_count: r.random_range(1..=4),
            radius_fraction: r.random_range(0.23..0.32),
        }
    }

    pub fn fit(self, seed: u64, p: &PhoneProgram, island_height: f32) -> RearCamera {
        let Self {
            camera_layout,
            mut island_span,
            center,
            island_roundness,
            lens_count,
            ..
        } = self;
        // Fit the full camera enclosure onto the rounded rear cover. Resolve this
        // before packing lenses: no later mesh rescale can invalidate their layout.
        let max_z = center.y.abs() + island_span.y * 0.5;
        let allowed_x = p.span.x
            * 0.47
            * (1. - (max_z / (p.span.y * 0.47)).powf(p.roundness))
                .max(0.01)
                .powf(1. / p.roundness)
            * 0.97;
        let fit = ((allowed_x - center.x.abs()) * 2. / island_span.x).clamp(0.1, 1.);
        island_span.x *= fit;
        if camera_layout == 2 {
            island_span.y *= fit;
        }
        let columns = if camera_layout == 1 {
            lens_count
        } else if camera_layout == 3 {
            1
        } else {
            lens_count.min(2)
        };
        let rows = lens_count.div_ceil(columns);
        let cell = island_span / Vec2::new(columns as f32, rows as f32);
        let lens_radius = cell.min_element() * self.radius_fraction;
        let lens_centers = std::array::from_fn(|i| {
            if i >= lens_count {
                return center;
            }
            // Keep the last odd lens centered, rather than a redundant empty cell.
            let row = i / columns;
            let row_count = (lens_count - row * columns).min(columns);
            center
                + Vec2::new(
                    (i % columns) as f32 - (row_count - 1) as f32 * 0.5,
                    row as f32 - (rows - 1) as f32 * 0.5,
                ) * cell
                    * 0.80
        });
        let (lens_radius, lens_radii) = optics::rear_radii(seed, lens_count, lens_radius);
        let mut optics = stream(seed, u64::from_le_bytes(*b"RearLens"));
        RearCamera {
            camera_layout: [
                RearMount::CornerPlate,
                RearMount::Crossbar,
                RearMount::Medallion,
                RearMount::VerticalPill,
            ][camera_layout as usize],
            island_center: center,
            island_span,
            island_roundness,
            island_height,
            lens_count,
            lens_centers,
            lens_radius,
            lens_radii,
            barrel_height: p.face_height,
            optical_fraction: optics.random_range(0.61..0.85),
            glazed_island: optics.random_bool(0.51),
            folded_window: None,
            rear_flash: None,
        }
    }
}
