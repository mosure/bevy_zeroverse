use super::*;
use crate::scene::procedural_indoor::geometry::Geometry;

impl Builder<'_> {
    pub(super) fn venetian(&mut self, o: &WindowOpening) {
        let tilt = self
            .fixed_angle
            .unwrap_or_else(|| self.p.venetian_angle(self.tilt, self.coverage));
        let stock = self.p.slats;
        let layout = stock.map(|s| s.layout(self.height(), self.p.slat_pitch, self.coverage, tilt));
        let n = layout.map_or_else(
            || (self.height() / self.p.slat_pitch).floor().clamp(2., 80.) as usize,
            |l| l.count,
        );
        let pitch = self.height() / n as f32;
        let depth = stock.map_or((pitch * 1.07).min(0.092), |s| s.depth_m);
        let step = 0.004 + (pitch - 0.004) * self.coverage;
        let drop = |i: usize| layout.map_or(i as f32 * step, |l| l.drop_at(i));
        let top = self.top() - layout.map_or(depth * 0.5, |l| l.top + 0.002);
        let width = self.width() - 0.038;
        let center = self.center();
        let blade_label = stock
            .and_then(|_| {
                crate::scene::procedural_indoor::materials::coated_stock::slot(
                    self.p.slat_material,
                    self.p.finish_slot,
                )
            })
            .map_or_else(|| self.label.clone(), |slot| format!("blinds#finish{slot}"));
        let g = self.a.part(self.p.slat_material, &blade_label);
        let rotation = self.tf.rotation * Quat::from_rotation_x(-FRAC_PI_2 + tilt);
        // Cut the curved profile once. Translation preserves its normals, edge
        // faces, winding and vertex order across the whole blind.
        let mut blade = Geometry::default();
        cloth::sheet_with_thickness(
            &mut blade,
            Transform::from_rotation(rotation),
            [1, 6],
            Vec2::new(width, depth),
            stock.map_or(0.0012, |s| s.thickness_m),
            |u, v| {
                Vec3::new(
                    (u - 0.5) * width,
                    (v - 0.5) * depth,
                    stock.map_or(0.003, |s| s.crown_m) * (1. - (v * 2. - 1.).powi(2)),
                )
            },
        );
        let timber = stock.is_some() && self.p.slat_material == Surface::WoodEdge;
        if timber {
            for uv in &mut blade.uvs {
                uv.swap(0, 1);
            }
        }
        let cut_seed = if self.p.tilt_spread_rad.is_some() {
            installation_seed(self.p, o)
        } else {
            self.p.identity
        };
        let mut cuts = stream(cut_seed, 0x534c4154435554);
        g.positions.reserve(blade.positions.len() * n);
        g.normals.reserve(blade.normals.len() * n);
        g.uvs.reserve(blade.uvs.len() * n);
        g.indices.reserve(blade.indices.len() * n);
        for i in 0..n {
            let center = self
                .tf
                .transform_point(Vec3::new(center, top - drop(i), 0.108));
            let cut = if timber {
                Vec2::new(cuts.random_range(0.0..1.5), cuts.random_range(0.0..3.))
            } else {
                Vec2::new(0., i as f32 * pitch)
            };
            g.append_translated(&blade, center, cut);
        }
        let (rail_height, under) =
            layout.map_or((0.012, -depth * 0.5), |l| (0.014, l.bottom - 0.0005));
        let bottom = top - drop(n - 1) + under - rail_height * 0.5;
        g.cuboid(
            Vec3::new(width, rail_height, depth),
            0.001,
            Transform::from_translation(self.tf.transform_point(Vec3::new(center, bottom, 0.108)))
                .with_rotation(self.tf.rotation),
        );
        for x in [
            self.lo.x + self.width() * 0.18,
            self.hi.x - self.width() * 0.18,
        ] {
            for z in [0.108 - depth * 0.48, 0.108 + depth * 0.48] {
                self.tube(
                    Surface::Fabric,
                    &[Vec3::new(x, self.top(), z), Vec3::new(x, bottom, z)],
                    0.0013,
                );
            }
        }
    }
}
