//! Both sides and the edges of each sheet meet at one physical fold.
use super::*;
use crate::scene::procedural_indoor::materials::paper::notices;
mod legacy;

const MAX_RADIUS: f32 = 0.0057;

impl Pinup {
    // Short reminders still need enough paper under the pin head. On larger
    // sheets limit the hole to the upper margin, away from the headline.
    fn maximum_inset(&self) -> f32 {
        (0.084 * self.size.y - MAX_RADIUS).clamp(0.0063, 0.023)
    }

    pub(crate) fn pin_strip_fraction(&self) -> f32 {
        (self.maximum_inset() + MAX_RADIUS) / self.size.y
    }

    #[cfg(test)]
    pub(crate) fn pin_discs(&self, version: u32) -> impl Iterator<Item = (Vec2, f32)> {
        let head = PinHead::sample(self.seed);
        anchors(self, version).map(move |at| (at, head.radius))
    }
}

struct Sheet {
    tf: Transform,
    half: Vec2,
    thick: f32,
    lift: f32,
    bend: f32,
}

impl Sheet {
    fn sample(o: &IndoorObject, note: &Pinup, face: f32, stock: &mut impl Rng) -> Self {
        let size = note.size;
        let thick = stock
            .random_range(0.00015_f32..0.00042)
            .min(o.size.z * 0.025);
        let looseness = stock.random::<f32>();
        let lift = (size.y * 0.032 * looseness * looseness)
            .min(0.004)
            .min(o.size.z * 0.08);
        Self {
            tf: Transform::from_xyz(note.center.x, note.center.y, face)
                .with_rotation(Quat::from_rotation_z(note.yaw)),
            half: size * 0.5,
            thick,
            lift,
            bend: size.y * stock.random_range(-0.36..-0.13),
        }
    }
    fn height(&self, y: f32) -> f32 {
        self.lift * ((self.bend - y) / (self.bend + self.half.y)).clamp(0., 1.)
    }
    fn point(&self, p: Vec2, front: bool) -> Vec3 {
        self.tf
            .transform_point(p.extend(self.height(p.y) + if front { self.thick } else { 0. }))
    }
    fn normal(&self, y0: f32, y1: f32) -> Vec3 {
        self.tf.rotation
            * Vec3::new(0., (self.height(y0) - self.height(y1)) / (y1 - y0), 1.).normalize()
    }

    fn printed_front(&self, g: &mut Geometry, tile: usize) {
        let h = self.half;
        for [y0, y1] in [[-h.y, self.bend], [self.bend, h.y]] {
            let corners = [
                Vec2::new(-h.x, y0),
                Vec2::new(h.x, y0),
                Vec2::new(h.x, y1),
                Vec2::new(-h.x, y1),
            ];
            g.vertex_quad(
                corners.map(|p| self.point(p, true)),
                [self.normal(y0, y1); 4],
                corners.map(|p| {
                    notices::uv(
                        tile,
                        Vec2::new(0.5 + 0.5 * p.x / h.x, 0.5 - 0.5 * p.y / h.y),
                    )
                }),
            );
        }
    }
    fn edges(&self, g: &mut Geometry) {
        let half = self.half;
        let bend = self.bend;
        let rear = [
            Vec2::new(-half.x, -half.y),
            Vec2::new(-half.x, bend),
            Vec2::new(half.x, bend),
            Vec2::new(half.x, -half.y),
        ]
        .map(|p| self.point(p, false));
        g.metric_quad(rear, (rear[1] - rear[0]).cross(rear[2] - rear[0]));
        let rim = [
            -half,
            Vec2::new(half.x, -half.y),
            Vec2::new(half.x, bend),
            half,
            Vec2::new(-half.x, half.y),
            Vec2::new(-half.x, bend),
        ];
        for (i, &u) in rim.iter().enumerate() {
            let v = rim[(i + 1) % rim.len()];
            g.metric_quad(
                [
                    self.point(u, true),
                    self.point(u, false),
                    self.point(v, false),
                    self.point(v, true),
                ],
                self.tf.rotation * (-(v - u).perp()).extend(0.),
            );
        }
    }
}

pub(in super::super) fn build(
    a: &mut Assembly,
    o: &IndoorObject,
    note: &Pinup,
    index: usize,
    face: f32,
    version: u32,
) {
    let mut stock = stream(note.seed, u64::from_le_bytes(*b"NoteForm"));
    let sheet = Sheet::sample(o, note, face, &mut stock);
    if version >= notices::VERSION {
        let label = format!(
            "paper#finish{}#uv_local",
            notices::slot(o, index / notices::TILES)
        );
        sheet.printed_front(
            a.part(Surface::PrintedPaper, &label),
            index % notices::TILES,
        );
        sheet.edges(a.part(Surface::Paper, "paper"));
    } else {
        let x = legacy::front(a, o, note, &sheet, &mut stock);
        sheet.edges(a.part(Surface::Paper, o.kind.class_name()));
        if version < super::super::board_section::TACKBOARD_VERSION {
            let pin = Vec2::new(x, note.size.y * 0.41);
            let pin_depth = o.size.z * 0.012;
            a.part(Surface::Chrome, o.kind.class_name()).ellipsoid(
                Vec3::new(0.002, 0.002, pin_depth),
                Transform::from_translation(sheet.point(pin, true) + Vec3::Z * pin_depth * 0.55),
            );
            return;
        }
    }
    let head = PinHead::sample(note.seed);
    for pin in anchors(note, version) {
        head.attach(a, o, sheet.point(pin, true));
    }
}

fn anchors(note: &Pinup, version: u32) -> impl Iterator<Item = Vec2> {
    let mut r = stream(note.seed, u64::from_le_bytes(*b"PinHoles"));
    let s = note.size;
    let paired = s.x >= 0.14
        && r.random_bool(f64::from(
            (0.08 + 1.85 * (s.x - 0.14) + 0.7 * (s.y - 0.16).max(0.)).clamp(0., 0.86),
        ));
    let first_x = if paired {
        -s.x * 0.5 + r.random_range(0.009..0.026)
    } else {
        s.x * r.random_range(-0.20..0.20)
    };
    let top = |r: &mut rand_chacha::ChaCha8Rng| {
        let distance = if version < super::PIN_STRIP_VERSION {
            r.random_range(0.007_f32..0.023).min(s.y * 0.24)
        } else {
            r.random_range(0.006..note.maximum_inset())
        };
        s.y * 0.5 - distance
    };
    let first = Vec2::new(first_x, top(&mut r));
    let second = paired.then(|| Vec2::new(s.x * 0.5 - r.random_range(0.009..0.026), top(&mut r)));
    std::iter::once(first).chain(second)
}

/// The pin enters the flat, attached portion of the sheet. Only the exposed
/// head is meshed. Very shallow installations constrain its height.
struct PinHead {
    domed: bool,
    radius: f32,
    height: f32,
}

impl PinHead {
    fn sample(seed: u64) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"PinHeads"));
        let domed = r.random_bool(0.46);
        let radius = r.random_range(0.0031..MAX_RADIUS);
        let height = if domed {
            r.random_range(0.0013_f32..0.0029)
        } else {
            r.random_range(0.005..0.011)
        };
        Self {
            domed,
            radius,
            height,
        }
    }

    fn attach(&self, a: &mut Assembly, o: &IndoorObject, contact: Vec3) {
        let room = o.size.z * 0.5 - contact.z;
        let height = self.height.min(room * 0.96);
        let radius = self.radius;
        let (surface, profile) = if self.domed {
            (
                Surface::Chrome,
                [
                    (radius, -0.00010),
                    (radius, height * 0.21),
                    (radius * 0.81, height * 0.64),
                    (radius * 0.45, height * 0.93),
                    (0., height),
                ],
            )
        } else {
            (
                Surface::Plastic,
                [
                    (radius, -0.00010),
                    (radius * 0.96, height * 0.15),
                    (radius * 0.51, height * 0.66),
                    (radius * 0.80, height * 0.93),
                    (0., height),
                ],
            )
        };
        a.part(surface, o.kind.class_name()).lathe(
            &profile,
            10,
            Transform::from_translation(contact)
                .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{
        architecture::overlap_tests::intersection_area, objects::audit::fixture,
    };

    #[test]
    fn both_pushpin_heads_fit_inside_the_sheet_and_touch_its_flat_upper_face() {
        let mut paired = 0;
        for seed in 0..96 {
            for size in [Vec2::new(0.07, 0.038), Vec2::new(0.297, 0.42)] {
                let note = Pinup {
                    center: Vec2::ZERO,
                    size,
                    yaw: 0.,
                    seed,
                };
                let points: Vec<_> = anchors(&note, super::super::PIN_STRIP_VERSION).collect();
                if points.len() == 2 {
                    paired += 1;
                    assert!(size.x > 0.14 && points[1].x - points[0].x > size.x * 0.5);
                }
                for p in points {
                    assert!((size * 0.5 - p.abs()).min_element() > MAX_RADIUS && p.y > 0.);
                    assert!(size.y * 0.5 - p.y + MAX_RADIUS <= note.pin_strip_fraction() * size.y);
                }
            }
        }
        assert!((16..85).contains(&paired));
    }

    #[test]
    fn archived_ink_and_photos_share_one_continuous_piece_of_paper() {
        let o = fixture(ObjectKind::NoticeBoard, 0);
        let mut photos = 0;
        let mut plain = 0;
        for seed in 0..32 {
            let note = Pinup {
                center: Vec2::new(0.35, 0.42),
                size: Vec2::new(0.18, 0.14),
                yaw: 0.47,
                seed,
            };
            let mut a = Assembly::default();
            build(&mut a, &o, &note, 0, 0.012, notices::VERSION - 1);
            let mut faces = Vec::new();
            let mut area = 0.;
            let mut photo = false;
            let mut front = 0f32;
            let mut back = f32::MAX;
            for ((s, _), g) in &a.parts {
                if !matches!(s, Surface::Paper | Surface::Art | Surface::Ink) {
                    continue;
                }
                for t in g.indices.as_chunks::<3>().0 {
                    let p = t.map(|i| Vec3::from(g.positions[i as usize]));
                    let cross = (p[1] - p[0]).cross(p[2] - p[0]);
                    if cross.z <= 1e-10 {
                        continue;
                    }
                    let q = p.map(|p| p.xy());
                    for &prev in &faces {
                        assert!(intersection_area(q, prev) < 2e-8, "overprint seed {seed}");
                    }
                    area += cross.z * 0.5;
                    for v in p {
                        front = front.max(v.z);
                        back = back.min(v.z);
                    }
                    if *s == Surface::Art {
                        photo = true;
                        for i in t {
                            assert!(g.uvs[*i as usize]
                                .iter()
                                .all(|v| (-1e-5..=1.00001).contains(v)));
                        }
                    }
                    assert!(cross.normalize().dot(Vec3::from(g.normals[t[0] as usize])) > 0.999);
                    faces.push(q);
                }
            }
            assert!((area - note.size.element_product()).abs() < 2e-7);
            assert!(back > 0.012 && front <= 0.012 + 0.0045);
            if photo {
                photos += 1;
            } else {
                plain += 1;
            }
        }
        assert!(photos >= 4 && plain >= 4);
    }
}
