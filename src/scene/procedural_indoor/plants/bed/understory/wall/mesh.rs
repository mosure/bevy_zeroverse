//! Boxes are open at the lip, with a separate recessed surface for the
//! growing medium. Shoots that spill forward clear the front of the box
//! below, including when that row is staggered sideways.
use super::*;

impl Trays {
    pub(super) fn build(&self, a: &mut Assembly, o: &IndoorObject) {
        self.rails(o, |c, size| {
            a.box_part(Surface::Metal, "other_prop", c, size, 0.)
        });
        let flower = self.pigment.map(|i| format!("plant#finish{i}"));
        let soil = self.medium.label(soil::Layer::Bed);
        for row in &self.rows {
            row.box_mesh(a, self.finish, self.lip_m, &soil);
            for plant in &row.plants {
                plant.build(a, row.max_m.z, o.size.z * 0.5, flower.as_deref());
            }
        }
    }
}

impl Plant {
    pub(super) fn build(&self, a: &mut Assembly, front: f32, limit: f32, flower: Option<&str>) {
        self.foliage(a, flower);
        if self.trail_m > 0. {
            self.cascade(a, front, limit);
        }
    }

    pub(super) fn sight_box(&self, limit: f32, emit: &mut impl FnMut(Vec3, Vec3)) {
        let c = &self.cluster;
        let near = c.root.z - c.reach;
        let far = if self.trail_m > 0. {
            limit
        } else {
            c.root.z + c.reach
        };
        // The last node is the centre of the sloping end ring.
        let lo = Vec3::new(
            c.root.x - self.spread_m,
            c.root.y - (self.trail_m + TIP_RADIUS_M).max(0.010),
            near,
        );
        let hi = Vec3::new(c.root.x + self.spread_m, c.root.y + c.rise, far);
        emit((lo + hi) * 0.5, (hi - lo) * 0.5);
    }
}

impl Row {
    pub(super) fn box_mesh(&self, a: &mut Assembly, finish: Surface, lip: f32, soil: &str) {
        let lo = self.min_m;
        let hi = self.max_m;
        let ring = |y, end, back, front| {
            [
                Vec3::new(lo.x + end, y, lo.z + back),
                Vec3::new(hi.x - end, y, lo.z + back),
                Vec3::new(hi.x - end, y, hi.z - front),
                Vec3::new(lo.x + end, y, hi.z - front),
            ]
        };
        let base = ring(lo.y, lip, 0., (hi.z - lo.z) * 0.135);
        let top = ring(hi.y, 0., 0., 0.);
        let edge = ring(hi.y, lip, lip, lip);
        let earth = ring(hi.y - SOIL_RECESS_M, lip, lip, lip);
        let g = a.part(finish, "other_prop");
        g.metric_quad(base, Vec3::NEG_Y);
        for (i, n) in [Vec3::NEG_Z, Vec3::X, Vec3::Z, Vec3::NEG_X]
            .into_iter()
            .enumerate()
        {
            let j = (i + 1) % 4;
            g.metric_quad([base[i], base[j], top[j], top[i]], n);
            g.metric_quad([top[i], top[j], edge[j], edge[i]], Vec3::Y);
            g.metric_quad([edge[i], edge[j], earth[j], earth[i]], -n);
        }
        a.part(Surface::Soil, soil).metric_quad(earth, Vec3::Y);
    }
}
