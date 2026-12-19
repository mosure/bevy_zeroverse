//! A narrow nursery bed and wires tensioned between actual wall brackets.
//! Wire roots follow the box. The upper bar may train the same plants into
//! a fan, a skewed espalier or a diamond lattice.
use super::*;
mod vine;
use vine::Vine;

#[derive(serde::Serialize)]
pub(super) struct Frame {
    finish: Surface,
    medium: soil::Medium,
    pigment: Option<usize>,
    bed: Row,
    rails: [(Vec3, Vec3); 2],
    vines: Vec<Vine>,
    crossed: bool,
}

impl Frame {
    pub(super) fn sample(o: &IndoorObject, stock: Collection) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"IvyClimb"));
        let finish = [Surface::Metal, Surface::WoodEdge, Surface::Terracotta][r.random_range(0..3)];
        let pigment = r.random_bool(0.73).then(|| exterior::petal_slot(o.seed));
        let crossed = r.random_bool(0.34);
        let half = o.size.x * 0.5;
        let width = half
            * if crossed {
                0.98
            } else {
                r.random_range(0.42..1.)
            };
        let base = (half - width) * r.random_range(-0.87..0.87);
        let h = r.random_range(0.134..0.256);
        let back = -o.size.z * 0.5;
        let mut bed = Row {
            min_m: Vec3::new(base - width, 0., back + 0.022),
            max_m: Vec3::new(
                base + width,
                h,
                back + o.size.z * r.random_range(0.63..0.88),
            ),
            plants: Vec::new(),
        };
        let pitch = r.random_range(0.26..0.535);
        let count = ((2. * width / pitch).round() as usize).clamp(3, if crossed { 7 } else { 12 });
        let rail_radius = r.random_range(0.010..0.024);
        let z = back + o.size.z * 0.34;
        let top_width = if crossed {
            width
        } else {
            half * r.random_range(0.77..0.98)
        };
        let shift = (half - top_width) * r.random_range(-0.74..0.74);
        let scale = |b: f32| (b - 0.068).max(0.15);
        let rails = [
            (
                Vec3::new(base, h + 0.047, z),
                Vec3::new(2. * width, rail_radius * 2., 0.027),
            ),
            (
                Vec3::new(shift, o.size.y - 0.071, z),
                Vec3::new(2. * top_width, rail_radius * 2., 0.027),
            ),
        ];
        let tint = nursery::accent(&mut r, stock);
        let vigor = r.random_range(0.47..0.95);
        let mut vines = Vec::with_capacity(count * if crossed { 2 } else { 1 });
        let gap = 1. / (count - 1) as f32;
        for j in 0..count {
            let slot = j as f32 * gap;
            let line = |t: f32, u: f32| {
                [
                    rails[0].0 + Vec3::X * ((2. * t - 1.) * scale(width)),
                    rails[1].0 + Vec3::X * ((2. * u - 1.) * scale(top_width)),
                ]
            };
            let rare = r.random_bool(0.34);
            let color = if rare { tint } else { "plant" };
            let next = if crossed { gap * 0.77 } else { 0. };
            if j + 1 < count && crossed {
                vines.push(Vine::sample(
                    &mut r,
                    line(slot + next, slot),
                    color,
                    vigor * 0.74,
                    true,
                ));
            }
            vines.push(Vine::sample(
                &mut r,
                line(slot, (slot + next).min(1.)),
                color,
                vigor,
                false,
            ));
        }
        if r.random_bool(0.77) {
            let grow = nursery::Stock::sample(o.seed, stock, pigment.is_some());
            let height = (o.size.y * 0.19).min(0.30);
            grow.plant(&mut bed, height, 1, 0);
            // These boxes can come closer to the front of the installation
            // than the shallow trays. Keep the fan wide along the wall.
            for plant in &mut bed.plants {
                let c = &mut plant.cluster;
                c.reach = c.reach.min(o.size.z * 0.5 - c.root.z);
            }
        }
        Self {
            finish,
            medium: soil::Medium::sample(o),
            pigment,
            bed,
            rails,
            vines,
            crossed,
        }
    }

    fn brackets(&self, o: &IndoorObject, mut emit: impl FnMut(Vec3, Vec3)) {
        let back = -0.5 * o.size.z;
        let (lo, hi) = (self.bed.min_m, self.bed.max_m);
        for x in [0.16, 0.84] {
            let p = lo.lerp(hi, x);
            emit(
                Vec3::new(p.x, 0.42 * hi.y, 0.5 * (back + lo.z + 0.003)),
                Vec3::new(0.069, hi.y * 0.66, lo.z + 0.003 - back),
            );
        }
        for (c, size) in self.rails {
            emit(c, size);
            let depth = c.z - 0.5 * size.z + 0.003 - back;
            for x in [-0.37, 0.37] {
                emit(
                    Vec3::new(c.x + x * size.x, c.y, back + 0.5 * depth),
                    Vec3::new(0.049, size.y * 0.84, depth),
                );
            }
        }
    }

    pub(super) fn build(&self, a: &mut Assembly, o: &IndoorObject) {
        self.brackets(o, |c, s| a.box_part(Surface::Metal, "other_prop", c, s, 0.));
        self.bed
            .box_mesh(a, self.finish, 0.013, &self.medium.label(soil::Layer::Bed));
        let flower = self.pigment.map(|i| format!("plant#finish{i}"));
        for p in &self.bed.plants {
            p.build(a, self.bed.max_m.z, o.size.z * 0.5, flower.as_deref());
        }
        let soil = self.bed.max_m.y - SOIL_RECESS_M;
        for vine in &self.vines {
            vine.build(a, o, soil, flower.as_deref());
        }
    }

    pub(super) fn sight_boxes(&self, o: &IndoorObject, mut emit: impl FnMut(Vec3, Vec3)) {
        self.brackets(o, |c, s| emit(c, 0.5 * s));
        let (lo, hi) = (self.bed.min_m, self.bed.max_m);
        emit((hi + lo) * 0.5, (hi - lo) * 0.5);
        for p in &self.bed.plants {
            p.sight_box(o.size.z * 0.5, &mut emit);
        }
        for v in &self.vines {
            v.sight_boxes(o, self.bed.max_m.y, &mut emit);
        }
    }
}

#[cfg(test)]
#[test]
fn climbers_rise_from_their_actual_bed_and_wires_connect_to_both_rails() {
    use crate::scene::procedural_indoor::plants::bed::tests::heights;
    let mut wires = 0;
    let mut crossed = 0;
    for seed in 0..128 {
        let o = super::tests::fixture(seed);
        let frame = Frame::sample(&o, stock(&o).unwrap());
        crossed += usize::from(frame.crossed);
        let mut a = Assembly::default();
        frame.build(&mut a, &o);
        let soil = a
            .parts
            .iter()
            .find(|((s, _), _)| *s == Surface::Soil)
            .unwrap()
            .1;
        for v in &frame.vines {
            for (p, (c, s)) in v.wire.into_iter().zip(frame.rails) {
                assert!((p - c).abs().cmplt(s * 0.5).all());
            }
            let root = v.wire[0] + Vec3::Z * 0.034;
            let expected = frame.bed.max_m.y - SOIL_RECESS_M;
            assert!(heights(soil, root.xz()).any(|y| (expected - y).abs() < 0.00001));
            wires += 1;
        }
    }
    eprintln!("{wires} wires, {crossed} crossed frames");
    assert!(wires > 550 && (22..74).contains(&crossed));
}
