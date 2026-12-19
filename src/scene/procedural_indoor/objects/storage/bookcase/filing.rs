//! Bound document files. The insert and eyelet replace areas of the spine.
//! The hole opens into the space between the papers and the folded cover.
use super::*;
use crate::scene::procedural_indoor::materials::variants;

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub(in super::super) struct Folder {
    stock: Surface,
    slot: usize,
    gauge: f32,
    fill: f32,
    eye_y: Option<f32>,
    label: Option<[f32; 2]>,
    marks: usize,
    stripe: bool,
}

impl Folder {
    pub(super) fn has_insert(self) -> bool {
        self.label.is_some()
    }

    pub(super) fn sample(lot: u64, seed: u64, s: Vec3) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"FileCopy"));
        let mut batch = stream(
            if r.random_bool(0.73) { lot } else { seed },
            u64::from_le_bytes(*b"FileFold"),
        );
        let stock = [
            Surface::Plastic,
            Surface::FabricAlt,
            Surface::Plastic,
            Surface::Leather,
        ][batch.random_range(0..4)];
        let slot = batch.random_range(0..variants::COUNT);
        let gauge = batch.random_range(0.0012..0.0027);
        let eye_y =
            (s.x >= 0.043 && batch.random_bool(0.78)).then(|| s.y * batch.random_range(0.22..0.29));
        let label = batch.random_bool(0.88).then(|| {
            [
                s.y * batch.random_range(0.50..0.69),
                s.y * batch.random_range(0.78..0.94),
            ]
        });
        Self {
            stock,
            slot,
            gauge,
            eye_y,
            label,
            marks: r.random_range(0..=4),
            fill: r.random_range(0.44..0.96),
            stripe: r.random_bool(0.51),
        }
    }

    pub(super) fn build(self, a: &mut Assembly, s: Vec3, tf: Transform, index: Option<char>) {
        let (w, d, h) = (s.x * 0.5, s.z * 0.5, s.y);
        let t = self.gauge;
        let pt = |x, y, z| tf.transform_point(Vec3::new(x, y, z));
        let face = |g: &mut Geometry, x: [f32; 2], y: [f32; 2], z: f32, n: Vec3| {
            g.metric_quad(
                [
                    pt(x[0], y[0], z),
                    pt(x[1], y[0], z),
                    pt(x[1], y[1], z),
                    pt(x[0], y[1], z),
                ],
                tf.rotation * n,
            );
        };
        let cover = format!("books#finish{}", self.slot);
        let stock = a.part(self.stock, &cover);
        stock.reserve_first_quads(20 + if self.eye_y.is_some() { 24 } else { 0 });
        let mut foot = 0.;
        if let Some(y) = self.eye_y {
            face(stock, [-w, w], [0., y - w], d, Vec3::Z);
            face(stock, [t - w, w - t], [0., y - w], d - t, Vec3::NEG_Z);
            foot = y + w;
        }
        face(stock, [t - w, w - t], [foot, h], d - t, Vec3::NEG_Z);
        if let Some([lo, hi]) = self.label {
            face(stock, [-w, w], [foot, lo], d, Vec3::Z);
            face(stock, [-w, w], [hi, h], d, Vec3::Z);
            for side in [-1., 1.] {
                face(stock, [side * w * 0.78, side * w], [lo, hi], d, Vec3::Z);
            }
        } else {
            face(stock, [-w, w], [foot, h], d, Vec3::Z);
        }
        // Folded boards with a square spine and side covers which close
        // towards the paper block. Each panel shares its bearing edges.
        let edge = (w - t) * self.fill;
        for side in [-1., 1.] {
            let x = side * w;
            let inner = side * (w - t);
            let tip = side * (edge + t);
            let lip = side * edge;
            for (a, b, n) in [
                ((x, d), (tip, -d), side * Vec3::X),
                ((lip, -d), (inner, d - t), -side * Vec3::X),
                ((tip, -d), (lip, -d), Vec3::NEG_Z),
            ] {
                stock.metric_quad(
                    [
                        pt(a.0, 0., a.1),
                        pt(b.0, 0., b.1),
                        pt(b.0, h, b.1),
                        pt(a.0, h, a.1),
                    ],
                    tf.rotation * n,
                );
            }
            for (y, n) in [(0., Vec3::NEG_Y), (h, Vec3::Y)] {
                stock.metric_quad(
                    [
                        pt(x, y, d),
                        pt(tip, y, -d),
                        pt(lip, y, -d),
                        pt(inner, y, d - t),
                    ],
                    tf.rotation * n,
                );
            }
        }
        for (y, n) in [(0., Vec3::NEG_Y), (h, Vec3::Y)] {
            stock.metric_quad(
                [
                    pt(-w, y, d),
                    pt(w, y, d),
                    pt(w - t, y, d - t),
                    pt(t - w, y, d - t),
                ],
                tf.rotation * n,
            );
        }
        if let Some(y) = self.eye_y {
            self.eyelet(a, &cover, tf, Vec3::new(0., y, d), w);
        }
        if let Some([lo, hi]) = self.label {
            let tag = [-w * 0.78, w * 0.78];
            let lo = if let Some(code) = index {
                let fraction = if self.marks > 0 { 0.54 } else { 0.82 };
                let top = lo.lerp(hi, fraction);
                binding::index_card(
                    a,
                    code,
                    tf,
                    [
                        pt(tag[0], lo, d),
                        pt(tag[1], lo, d),
                        pt(tag[1], top, d),
                        pt(tag[0], top, d),
                    ],
                );
                top
            } else {
                lo
            };
            let band = (hi - lo) / (2. * self.marks as f32 + 3.);
            let mut y = lo;
            let mark = |i| {
                let line = lo + band * (1.5 + 2. * i as f32);
                let end = if i + 1 == self.marks {
                    w * 0.15
                } else {
                    w * 0.54
                };
                ([-w * 0.54, end], [line, line + band * 0.42])
            };
            let paper = a.part(Surface::Paper, "books");
            paper.reserve_first_quads(7 + 3 * self.marks);
            for i in 0..self.marks {
                let ([start, end], ys) = mark(i);
                face(paper, tag, [y, ys[0]], d, Vec3::Z);
                face(paper, [tag[0], start], ys, d, Vec3::Z);
                face(paper, [end, tag[1]], ys, d, Vec3::Z);
                y = ys[1];
            }
            let end = if self.stripe { hi - band } else { hi };
            face(paper, tag, [y, end], d, Vec3::Z);
            if self.stripe {
                face(a.part(Surface::Ink, "books"), tag, [end, hi], d, Vec3::Z);
            }
            if self.marks != 0 {
                let ink = a.part(Surface::Ink, "books");
                for i in 0..self.marks {
                    let (xs, ys) = mark(i);
                    face(ink, xs, ys, d, Vec3::Z);
                }
            }
        }
        // A central clamp joins the contents to the inside of the spine.
        let gap = (0.16 * d).max(0.012);
        let block = a.part(Surface::Paper, "books");
        block.cuboid(
            Vec3::new(2. * edge, h - 0.018, 2. * d - gap - 0.008),
            0.,
            tf.with_translation(pt(0., h * 0.5, (0.008 - gap) * 0.5)),
        );
        a.part(Surface::Metal, "books").cuboid(
            Vec3::new(edge * 1.5, h * 0.31, gap - t),
            0.,
            tf.with_translation(pt(0., h * 0.67, d - (gap + t) * 0.5)),
        );
    }

    fn eyelet(self, a: &mut Assembly, cover: &str, tf: Transform, origin: Vec3, w: f32) {
        let outer = (w * 0.62).min(0.015);
        let inner = outer - 0.0027;
        let t = self.gauge;
        // Three sectors per side. Project onto the surrounding rectangle
        // with exact corners so neither face has cracks or a second skin.
        let points = std::array::from_fn::<_, 12, _>(|i| {
            let u = (i % 3) as f32 * (2. / 3.) - 1.;
            let q = match i / 3 {
                0 => Vec2::new(1., u),
                1 => Vec2::new(-u, 1.),
                2 => Vec2::new(-1., -u),
                _ => Vec2::new(u, -1.),
            };
            let unit = q.normalize();
            let at = |v: Vec2, z: f32| tf.transform_point(origin + v.extend(z));
            [
                at(q * w, 0.),
                at(unit * outer, 0.),
                at(unit * inner, -0.0006),
                at(unit * inner, -t),
                at(q * Vec2::new(w - t, w), -t),
            ]
        });
        let z = tf.rotation * Vec3::Z;
        let skin = a.part(self.stock, cover);
        for i in 0..points.len() {
            let (p, q) = (points[i], points[(i + 1) % points.len()]);
            skin.metric_quad([p[0], q[0], q[1], p[1]], z);
            skin.metric_quad([p[3], q[3], q[4], p[4]], -z);
        }
        let rim = a.part(Surface::Metal, "books");
        rim.reserve_first_quads(30);
        for i in 0..points.len() {
            let (p, q) = (points[i], points[(i + 1) % points.len()]);
            rim.metric_quad([p[1], q[1], q[2], p[2]], z);
            rim.metric_quad([p[2], q[2], q[3], p[3]], tf.transform_point(origin) - p[2]);
        }
    }
}

#[test]
fn fitted_spines_have_a_recessed_grip_and_a_flush_card() {
    use crate::scene::procedural_indoor::objects::storage::tests::ray_hit;
    let mut counts = [0; 3];
    let mut finishes = std::collections::BTreeSet::new();
    for (i, w) in [0.032, 0.043, 0.060, 0.087].into_iter().enumerate() {
        for seed in 0..80 {
            let mut o = audit::fixture(ObjectKind::Books, seed);
            o.size = Vec3::new(w, if i % 2 == 0 { 0.331 } else { 0.227 }, 0.183);
            let f = Folder::sample(seed / 3, seed, o.size);
            let mut a = Assembly::default();
            f.build(&mut a, o.size, Transform::IDENTITY, None);
            let audit = audit::check(&o, &a).unwrap();
            assert!(audit.triangles < 220 && audit.batches <= 4);
            let (lo, hi) = a.bounds();
            assert!((hi - lo - o.size).abs().max_element() < 1e-6 && lo.y.abs() < 1e-6);
            assert!(a.parts.keys().all(|(_, s)| part_label(s) == "books"));
            finishes.insert((f.stock, f.slot));
            let hit = |x, y| {
                ray_hit(&a, Vec3::new(x, y, 0.5 * o.size.z + 0.02), Vec3::NEG_Z).unwrap() - 0.02
            };
            if let Some(y) = f.eye_y {
                counts[0] += 1;
                assert!((hit(0., y) - 0.08 * o.size.z).abs() < 1e-6);
                let bevel = hit((w * 0.31).min(0.015) - 0.001, y);
                assert!((0.00005..0.00060).contains(&bevel));
                assert!(hit(w * 0.4, y).abs() < 1e-6);
            } else {
                counts[1] += 1;
                assert!(hit(0., o.size.y * 0.25).abs() < 1e-6);
            }
            if let Some([l, h]) = f.label {
                counts[2] += 1;
                for j in 0..17 {
                    assert!(hit(0.0005, l + (h - l) * (j as f32 + 0.5) / 17.).abs() < 1e-6);
                }
            }
        }
    }
    assert!(counts[0] > 100 && counts[1] > 80 && counts[2] > 180);
    assert!(finishes.len() > 20);
}
