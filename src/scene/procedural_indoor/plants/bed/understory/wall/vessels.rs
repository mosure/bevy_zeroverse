//! Independently hung vessels, from staggered strings of kitchen herbs to
//! bowls that follow a rising or falling band. The hook, shell, growing
//! medium, foliage and visibility tests use the same local section.
use super::*;

#[derive(serde::Serialize)]
pub(super) struct Group {
    finish: Surface,
    medium: soil::Medium,
    pigment: Option<usize>,
    vessel: Section,
    pots: Vec<Pot>,
}

#[derive(serde::Serialize)]
struct Section {
    foot: f32,
    belly: f32,
    shoulder: f32,
    mouth: f32,
    exponent: f32,
    rim: f32,
}

#[derive(serde::Serialize)]
struct Pot {
    base: Vec3,
    radii: Vec2,
    height: f32,
    plants: Vec<Plant>,
    band: bool,
}

impl Group {
    pub(super) fn sample(o: &IndoorObject, collection: Collection) -> Self {
        let mut r = stream(o.seed, u64::from_le_bytes(*b"WallPots"));
        let finish = [
            Surface::Ceramic,
            Surface::Concrete,
            Surface::Metal,
            Surface::Terracotta,
        ][r.random_range(0..4)];
        let bowl = r.random_bool(0.46);
        let vessel = Section {
            foot: if bowl {
                r.random_range(0.32..0.62)
            } else {
                r.random_range(0.61..0.86)
            },
            belly: if bowl { 1. } else { r.random_range(0.72..0.92) },
            shoulder: if bowl {
                r.random_range(0.46..0.67)
            } else {
                r.random_range(0.22..0.45)
            },
            mouth: if bowl { r.random_range(0.83..1.) } else { 1. },
            exponent: if r.random_bool(0.66) {
                2.
            } else {
                r.random_range(2.6..4.8)
            },
            rim: r.random_range(0.06..0.18),
        };
        let pigment = r.random_bool(0.68).then(|| exterior::petal_slot(o.seed));
        let accent = nursery::accent(&mut r, collection);
        let habit = [
            Habit::sample(collection, &mut r),
            Habit::sample(collection, &mut r),
        ];
        let loose = r.random_bool(0.64);
        let phase = r.random_range(-PI..PI);
        let sweep = r.random_range(2.3..6.7);
        let pitch = r.random_range(0.385..0.76);
        let cols = (o.size.x / pitch).round().clamp(3., 9.) as usize;
        let step = o.size.x / cols as f32;
        let max_tiers =
            ((o.size.y / r.random_range(0.49..0.82)).round() as usize).clamp(1, (16 / cols).min(4));
        let single = r.random_bool(0.16);
        let width = r.random_range(0.295..0.415);
        let aspect = if bowl {
            r.random_range(0.61..1.14)
        } else {
            r.random_range(1.01..1.68)
        };
        let mut pots = Vec::with_capacity(cols * max_tiers);
        for col in 0..cols {
            let u = (col as f32 + 0.5) / cols as f32;
            let t = 0.5 + 0.5 * (phase + sweep * u).sin();
            let tiers = if single {
                1
            } else if loose && max_tiers > 1 && r.random_bool(0.41) {
                max_tiers - 1
            } else {
                max_tiers
            };
            let bay = o.size.y / tiers as f32;
            for tier in 0..tiers {
                let offset = if loose {
                    r.random_range(-0.084..0.084)
                } else {
                    0.
                };
                let rx = (width * step * r.random_range(0.79..1.08))
                    .clamp(0.091, 0.255)
                    .min(0.40 * step);
                let rz =
                    (rx * r.random_range(0.56..1.06)).clamp(o.size.z * 0.205, o.size.z * 0.319);
                let height = (rx * aspect * r.random_range(0.83..1.13))
                    .clamp(0.111, 0.298)
                    .min(0.46 * bay);
                let crown = (rx * r.random_range(1.58..2.64))
                    .clamp(0.228, 0.51)
                    .min(0.96 * bay - height);
                let band = (0.74 * t + 0.26 * r.random::<f32>()).clamp(0., 1.);
                let y = tier as f32 * bay + band * (bay - crown - height);
                let x = (u - 0.5) * o.size.x + offset * step;
                let base = Vec3::new(x, y, rz + 0.024 - 0.5 * o.size.z);
                let n = if rx > 0.163 && r.random_bool(0.80) {
                    2
                } else {
                    1
                };
                let mut plants = Vec::with_capacity(n);
                for j in 0..n {
                    let dx = if n == 1 {
                        0.
                    } else {
                        rx * if j == 0 { -0.32 } else { 0.32 }
                    };
                    let root = base
                        + Vec3::new(dx, height - SOIL_RECESS_M, rz * r.random_range(-0.17..0.18));
                    let reach = (0.5 * o.size.z - root.z.abs()) * r.random_range(0.82..0.98);
                    let spread_m = (step * (0.49 - offset.abs()) - dx.abs())
                        .min(rx * r.random_range(1.30..1.95));
                    let k = usize::from(r.random_bool(0.38));
                    let trail_m =
                        if collection != Collection::DryGarden && y > 0.20 && r.random_bool(0.33) {
                            (bay * r.random_range(0.47..1.28))
                                .min(0.88)
                                .min(root.y - 0.021)
                        } else {
                            0.
                        };
                    plants.push(Plant {
                        cluster: Cluster {
                            seed: r.random(),
                            reach: reach.min(spread_m),
                            root,
                            rise: crown * r.random_range(0.64..1.),
                            inflorescence: pigment.is_some() && r.random_bool(0.55),
                        },
                        habit: habit[k],
                        fullness: r.random_range(1.1..1.97),
                        spread_m,
                        trail_m,
                        leaf_label: if k == 0 { "plant" } else { accent },
                    });
                }
                pots.push(Pot {
                    base,
                    radii: Vec2::new(rx, rz),
                    height,
                    plants,
                    band: r.random_bool(0.53),
                });
            }
        }
        Self {
            finish,
            medium: soil::Medium::sample(o),
            pigment,
            vessel,
            pots,
        }
    }

    pub(super) fn build(&self, a: &mut Assembly, o: &IndoorObject) {
        let flower = self.pigment.map(|i| format!("plant#finish{i}"));
        let dye = exterior::label(self.finish, "other_prop", o.seed);
        let soil = self.medium.label(soil::Layer::Bed);
        for p in &self.pots {
            let (c, s) = p.bracket(o);
            a.box_part(Surface::Metal, "other_prop", c, s, 0.);
            let shape = &self.vessel;
            let r = p.radii.x;
            let h = p.height;
            let lip = shape.mouth * r;
            let inner = lip - (0.094 * r).clamp(0.008, 0.015);
            let outline = RevolvedOutline::superellipse(12, shape.exponent, p.radii / r);
            let tf = Transform::from_translation(p.base);
            let wall = [
                (0., 0.),
                (r * shape.foot, 0.),
                (r * shape.belly, h * shape.shoulder),
                (lip * 0.944, h * (1. - shape.rim)),
                (lip, h * (1. - shape.rim)),
                (lip, h),
                (inner, h),
                (inner, h - SOIL_RECESS_M),
            ];
            let outside = if p.band { "other_prop" } else { &dye };
            outline.sweep_range(
                a.part(self.finish, outside),
                &wall,
                0..3,
                ProfileJoints::Smooth,
                tf,
            );
            let lip_surface = if p.band && self.finish == Surface::Ceramic {
                Surface::Terracotta
            } else {
                self.finish
            };
            outline.sweep_range(
                a.part(lip_surface, &dye),
                &wall,
                3..7,
                ProfileJoints::Creased,
                tf,
            );
            outline.sweep(
                a.part(Surface::Soil, &soil),
                &[wall[7], (0., h - SOIL_RECESS_M)],
                ProfileJoints::Creased,
                tf,
            );
            for plant in &p.plants {
                // Pass in front of the widest pot below, even on a stagger.
                plant.build(a, o.size.z * 0.25, o.size.z * 0.5, flower.as_deref());
            }
        }
    }

    pub(super) fn sight_boxes(&self, o: &IndoorObject, mut emit: impl FnMut(Vec3, Vec3)) {
        for pot in &self.pots {
            let (c, s) = pot.bracket(o);
            emit(c, s * 0.5);
            let h = 0.5 * pot.height;
            emit(
                pot.base + Vec3::Y * h,
                Vec3::new(pot.radii.x, h, pot.radii.y),
            );
            for p in &pot.plants {
                p.sight_box(o.size.z * 0.5, &mut emit);
            }
        }
    }
}

impl Pot {
    fn bracket(&self, o: &IndoorObject) -> (Vec3, Vec3) {
        let wall = -o.size.z * 0.5;
        let z = self.base.z - 0.60 * self.radii.y;
        (
            Vec3::new(
                self.base.x,
                self.base.y + 0.63 * self.height,
                0.5 * (z + wall),
            ),
            Vec3::new(self.radii.x * 0.52, self.height * 0.34, z - wall),
        )
    }
}

#[cfg(test)]
#[test]
fn individual_pots_and_brackets_fit_and_the_roots_meet_their_own_soil() {
    use crate::scene::procedural_indoor::plants::bed::tests::heights;
    let mut total = 0;
    let mut roots = 0;
    for seed in 0..128 {
        let o = super::tests::fixture(seed);
        let g = Group::sample(&o, stock(&o).unwrap());
        let mut a = Assembly::default();
        g.build(&mut a, &o);
        let soil = a
            .parts
            .iter()
            .find(|((s, _), _)| *s == Surface::Soil)
            .unwrap()
            .1;
        for (i, p) in g.pots.iter().enumerate() {
            let (c, size) = p.bracket(&o);
            assert!((c.z - size.z * 0.5 + o.size.z * 0.5).abs() < 0.00001);
            assert!(c.z + size.z * 0.5 > p.base.z - 0.68 * p.radii.y);
            for other in &g.pots[..i] {
                assert!(
                    other.base.y + other.height < p.base.y
                        || p.base.y + p.height < other.base.y
                        || (other.base.x - p.base.x).abs() > p.radii.x + other.radii.x
                );
            }
            for plant in &p.plants {
                let q = plant.cluster.root;
                assert!(((q - p.base).xz() / p.radii).length() < 0.43);
                assert!(heights(soil, q.xz()).any(|y| (y - q.y).abs() < 1e-5));
                roots += 1;
            }
            total += 1;
        }
    }
    eprintln!("{total} vessels, {roots} grounded shoots");
    assert!(total > 700 && roots > total + 75);
}
