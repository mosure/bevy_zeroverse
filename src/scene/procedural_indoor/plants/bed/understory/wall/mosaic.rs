//! A living tapestry. Some frames are round planted medallions, others
//! span a wall or step down it in sections. Related foliage follows broad
//! drifts across the joints, over a continuous pad of low moss.
use super::*;
mod layout;
mod tuft;
use tuft::Tuft;

#[derive(serde::Serialize)]
pub(super) struct Panel {
    finish: Surface,
    pigment: Option<usize>,
    sections: Vec<Section>,
}

#[derive(serde::Serialize)]
struct Section {
    center: Vec3,
    radius: Vec2,
    exponent: f32,
    depth: f32,
    pad: f32,
    tufts: Vec<Tuft>,
}

impl Panel {
    pub(super) fn sample(o: &IndoorObject, stock: Collection) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"FernWall"));
        let circular = r.random_bool(0.36);
        let exponent = if circular {
            2.
        } else {
            r.random_range(4.5..14.)
        };
        let finish = [
            Surface::Metal,
            Surface::WoodEdge,
            Surface::Terracotta,
            Surface::Concrete,
        ][r.random_range(0..4)];
        let patches = layout::arrange(o, circular);
        let n = patches.len();
        let accent = nursery::accent(&mut r, stock);
        let pigment = r.random_bool(0.51).then(|| exterior::petal_slot(o.seed));
        let grain = Vec2::from_angle(r.random_range(0.0..TAU));
        let scale = r.random_range(2.3..6.8);
        let bias = r.random_range(0.03..0.64);
        let shift = r.random_range(-PI..PI);
        let density = r.random_range(9.8..19.4);
        let mut sections = Vec::with_capacity(n);
        let back = -0.5 * o.size.z;
        let depth = o.size.z * r.random_range(0.25..0.41);
        let rim = r.random_range(0.013..0.029);
        for patch in patches {
            let center = patch.center.extend(back);
            let radius = patch.radius;
            let pad = 1. - (rim / radius.min_element()).min(0.12);
            let mut s = Section {
                center,
                radius,
                exponent,
                depth,
                pad,
                tufts: Vec::new(),
            };
            let area = radius.element_product() * if circular { PI } else { 3.9 };
            let count = (area * density).round().clamp(4., (56 / n) as f32) as usize;
            let spacing = (area / count as f32).sqrt();
            let phase = r.random::<f32>();
            let contour = s.contour();
            s.tufts.reserve(count);
            for j in 0..count {
                // Pick a point on the actual inner polygon and contract
                // towards the hub. The square root avoids a bald outer ring.
                let turn = phase + 0.381_966 * j as f32 + r.random_range(-0.031..0.031);
                let rho = ((j as f32 + r.random_range(0.16..0.84)) / count as f32).sqrt();
                let uv = contour.perimeter_point(turn) * radius.x * pad * (0.965 * rho);
                let root = center + Vec3::new(uv.x, -uv.y, s.bed_depth());
                let wave = (root.xy().dot(grain) * scale
                    + shift
                    + 1.32 * (root.xy().perp_dot(grain) * 1.83).sin())
                .sin();
                let color = wave + r.random_range(-0.35..0.35) > bias;
                let room = Vec2::new(o.size.x * 0.5 - root.x.abs(), root.y.min(o.size.y - root.y));
                let envelope = (0.91 * room.min_element()).min(0.315);
                let spread = (spacing * r.random_range(0.78..1.35)).min(envelope);
                let finish = if color { accent } else { "plant" };
                let reach = (o.size.z * 0.5 - root.z) * r.random_range(0.42..0.98);
                s.tufts.push(Tuft::sample(
                    &mut r,
                    root,
                    spread,
                    reach,
                    stock,
                    finish,
                    pigment.is_some() && color,
                ));
            }
            sections.push(s);
        }
        Self {
            finish,
            pigment,
            sections,
        }
    }

    pub(super) fn build(&self, a: &mut Assembly, o: &IndoorObject) {
        let label = exterior::label(self.finish, "other_prop", o.seed);
        let flowers = self.pigment.map(|i| format!("plant#finish{i}"));
        for section in &self.sections {
            let tf = Transform::from_translation(section.center)
                .with_rotation(Quat::from_rotation_x(PI * 0.5));
            let r = section.radius.x;
            let inner = section.pad * r;
            let d = section.depth;
            let outline = section.contour();
            let profile = [
                (0., 0.),
                (r * 0.986, 0.),
                (r, d * 0.86),
                (r, d),
                (inner, d),
                (inner, section.bed_depth()),
            ];
            outline.sweep(
                a.part(self.finish, &label),
                &profile,
                ProfileJoints::Creased,
                tf,
            );
            // The same filtered plant material reads as ground-hugging
            // moss here, at a much finer scale than a distant hedge.
            let mat = a.part(Surface::Leaf, exterior::foliage::LABEL);
            let start = mat.uvs.len();
            outline.sweep(
                mat,
                &[profile[5], (0., section.bed_depth())],
                ProfileJoints::Creased,
                tf,
            );
            for uv in &mut mat.uvs[start..] {
                *uv = (Vec2::from_array(*uv) * 4.85 + section.center.xy()).to_array();
            }
            for plant in &section.tufts {
                plant.build(a, flowers.as_deref());
            }
        }
    }

    pub(super) fn sight_boxes(&self, _o: &IndoorObject, mut emit: impl FnMut(Vec3, Vec3)) {
        for s in &self.sections {
            // Approximate the backing in strips. Leave daylight between
            // adjacent disks and at the corners of a rounded frame.
            let bands = if s.exponent == 2. { 7 } else { 3 };
            let dy = s.radius.y / bands as f32;
            for i in 0..bands {
                let y = dy * (2. * i as f32 + 1.) - s.radius.y;
                let q = ((y.abs() - dy) / s.radius.y).max(0.);
                let width = s.radius.x * (1. - q.powf(s.exponent)).powf(1. / s.exponent);
                let z = 0.5 * s.depth;
                emit(s.center + Vec3::new(0., y, z), Vec3::new(width, dy, z));
            }
            for plant in &s.tufts {
                plant.sight_box(&mut emit);
            }
        }
    }
}

impl Section {
    fn contour(&self) -> RevolvedOutline {
        RevolvedOutline::superellipse(32, self.exponent, self.radius / self.radius.x)
    }
    fn bed_depth(&self) -> f32 {
        self.depth - 0.006
    }
}

#[cfg(test)]
#[test]
fn radial_crowns_grow_on_the_moss_inside_each_shaped_frame() {
    use crate::scene::procedural_indoor::plants::bed::tests::heights;
    let mut roots = 0;
    let mut disks = 0;
    for seed in 0..96 {
        let o = super::tests::fixture(seed);
        let panel = Panel::sample(&o, stock(&o).unwrap());
        let mut a = Assembly::default();
        panel.build(&mut a, &o);
        let pad = a
            .parts
            .iter_mut()
            .find(|((_, l), _)| l == exterior::foliage::LABEL)
            .unwrap()
            .1;
        // The shared grade test looks down Y. Turn this installation flat.
        for point in &mut pad.positions {
            point.swap(1, 2);
        }
        for (i, s) in panel.sections.iter().enumerate() {
            assert!((s.center.z + o.size.z * 0.5).abs() < 0.00001);
            for t in &panel.sections[..i] {
                assert!((s.center - t.center)
                    .xy()
                    .abs()
                    .cmpgt(s.radius + t.radius)
                    .any());
            }
            disks += usize::from(s.exponent == 2.);
            for p in &s.tufts {
                assert!(heights(pad, p.root.xy()).any(|z| (p.root.z - z).abs() < 0.00001));
                roots += 1;
            }
        }
    }
    eprintln!("{roots} tufts rooted, {disks} medallions");
    assert!(roots > 1250 && disks > 25);
}
