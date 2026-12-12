//! A plain drip dish can sit beneath a faceted or ribbed vessel. Join
//! the two actual boundaries at the seat, with no interior contact disks.
use super::*;
use crate::scene::procedural_indoor::geometry::Geometry;

impl Tray {
    pub(super) fn outer_section(&self) -> [(f32, f32); 5] {
        [
            (0., 0.),
            (self.base_radius_m, 0.),
            (self.radius_m, self.height_m),
            (self.radius_m - self.rail_m, self.height_m),
            (self.inner_radius_m, self.seat_m),
        ]
    }

    pub(super) fn round_dish(
        &self,
        g: &mut Geometry,
        foot: &RevolvedOutline,
        sides: u32,
        radius: f32,
        wall_bands: usize,
    ) {
        // Use an even number of arc segments at each straight side so the
        // bridge triangle can always land on its facing midpoint.
        let stride = if sides < 16 {
            2 * 12u32.div_ceil(sides)
        } else {
            1
        };
        let count = sides * stride;
        let dish = plain_outline(count);
        let n = (sides + count) as usize;
        // Four creased dish bands (one axis fan), one flat bridge
        // and the full vessel above it share a single material batch.
        g.reserve_mesh(
            8 * dish.meridians().len() + n + 2 * wall_bands * foot.meridians().len(),
            3 * (7 * count as usize + n + 2 * wall_bands * sides as usize),
        );
        dish.sweep(
            g,
            &self.outer_section(),
            ProfileJoints::Creased,
            Transform::IDENTITY,
        );
        let base = g.positions.len() as u32;
        let ring = base + sides;
        for (shape, r, len) in [(foot, radius, sides), (dish, self.inner_radius_m, count)] {
            for i in 0..len {
                let v = shape.facet_point(i as usize, 0.) * r;
                g.positions.push([v.x, self.seat_m, v.y]);
                g.uvs.push(v.to_array());
                g.normals.push(Vec3::Y.to_array());
            }
        }
        for i in 0..sides {
            let a = base + i;
            let b = base + (i + 1) % sides;
            let arc = |j: u32| ring + (stride * i + j) % count;
            g.indices.extend([a, b, arc(stride / 2)]);
            for j in 0..stride {
                let at = if j < stride / 2 { a } else { b };
                g.indices.extend([at, arc(j + 1), arc(j)]);
            }
        }
    }
}
