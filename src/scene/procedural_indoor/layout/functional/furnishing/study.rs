//! A lecture desk has one working edge. On a classroom island a place can
//! face any edge of a trapezoid. Work in each student's local frame and
//! reserve displays before a neighbour can set down a drink.
use super::*;
use crate::scene::procedural_indoor::{
    items::sizing,
    layout::dining_places::{nearest_edge, MAX_DINING_REACH_M},
    objects::{literature, tables},
    placement::rotated_half,
    program::STUDY_PLACES_VERSION,
};

mod supplies;

struct Place {
    id: usize,
    seed: u64,
    position: Vec2,
    yaw: f32,
    edge: Vec2,
    outward: Vec2,
    edge_yaw: f32,
    laptop: bool,
    page: bool,
    pencil: bool,
}

struct Desk<'a> {
    support: &'a IndoorObject,
    outline: Vec<Vec2>,
    amount: f32,
    group: bool,
}

impl IndoorManifest {
    pub(in crate::scene::procedural_indoor) fn is_lecture_desk(&self, desk: &IndoorObject) -> bool {
        self.generator_version >= STUDY_PLACES_VERSION
            && desk.kind == ObjectKind::Desk
            && desk.variant == tables::SHARED_ROW_VARIANT
            && !desk.neighbor
    }

    pub(in crate::scene::procedural_indoor) fn has_study_places(
        &self,
        support: &IndoorObject,
    ) -> bool {
        self.is_lecture_desk(support)
            || (self.generator_version >= STUDY_PLACES_VERSION
                && !support.neighbor
                && tables::is_classroom_table(support))
    }

    pub(super) fn dress_study_places(&mut self, support: &IndoorObject) {
        let amount = self.clutter.sample(support.seed);
        if amount == 0. || self.density == 0. {
            return;
        }
        let group = tables::is_classroom_table(support);
        let desk = Desk {
            support,
            outline: tables::outline(support),
            amount,
            group,
        };
        let local = support.transform().compute_affine().inverse();
        let mut places: Vec<_> = self
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::Chair && o.interaction_target == Some(support.id))
            .filter_map(|o| {
                let position = local.transform_point3(o.position).xz();
                let (edge, outward) = if group {
                    let (p, tangent) = nearest_edge(&desk.outline, position)?;
                    (p, -tangent.perp())
                } else {
                    (Vec2::new(position.x, support.size.z * 0.5), Vec2::Y)
                };
                let edge_yaw = outward.x.atan2(outward.y);
                let yaw = o.yaw - support.yaw;
                ((yaw - edge_yaw).cos() > 0.72).then_some(Place {
                    id: o.id,
                    seed: o.seed,
                    position,
                    yaw,
                    edge,
                    outward,
                    edge_yaw,
                    laptop: false,
                    page: false,
                    pencil: false,
                })
            })
            .collect();
        if places.is_empty() {
            return;
        }
        let digital = stream(self.seed, u64::from_le_bytes(*b"ClassPCs"))
            .random::<f32>()
            .powi(2);
        let laptop = if group {
            f64::from((0.08 + 0.24 * digital) * (0.60 + 0.66 * amount))
        } else {
            f64::from((0.075 + 0.51 * digital) * (0.60 + 0.64 * amount))
        };
        // Honour the existing clearance, reach and display-facing contract.
        // Reserve every screen before a neighbour can leave a bottle there.
        for p in &mut places {
            let mut r = stream(p.seed, u64::from_le_bytes(*b"StudyPCs"));
            p.laptop = r.random_bool(laptop)
                && self.place_study_laptop(support, p.id, support.size.x * support.size.z, &mut r);
        }
        let first = self.objects.len();
        for place in &mut places {
            desk.dress(self, place, digital);
        }
        // Settle a writing tool within the space left by the whole
        // group. A diagonal pen must not evict a neighbour's paper.
        for id in first..self.objects.len() {
            if self.objects[id].kind == ObjectKind::Pencil {
                desk.settle_pen(self, id);
            }
        }
        if self.generator_version
            >= crate::scene::procedural_indoor::clutter::pen_holder::case::VERSION
        {
            desk.supplies(self, &places);
        }
        if let Some(program) = self
            .assembly_diagnostics
            .programs
            .iter_mut()
            .find(|p| p.members.contains(&support.id))
        {
            program.members.extend(first..self.objects.len());
        }
    }
}

impl Desk<'_> {
    fn settle_pen(&self, scene: &mut IndoorManifest, id: usize) {
        let mut pen = scene.objects[id].clone();
        let mut r = stream(pen.seed, u64::from_le_bytes(*b"PenAngle"));
        let jitter = r.random_range(-0.18..0.18);
        let tilt = if r.random_bool(0.55) {
            jitter
        } else {
            r.random_range(-1.56..1.56)
        };
        let turn = if r.random_bool(0.46) {
            std::f32::consts::PI
        } else {
            0.
        };
        let angle = pen.yaw + turn;
        let slide = Quat::from_rotation_y(pen.yaw)
            * Vec3::new(
                r.random_range(-0.028..0.028),
                0.,
                r.random_range(-0.115..0.041),
            );
        for (delta, displacement) in [(tilt, slide), (jitter, 0.25 * slide), (0., Vec3::ZERO)] {
            pen.position = scene.objects[id].position + displacement;
            pen.yaw = angle + delta;
            if scene.orient_and_check_prop(&mut pen, self.support, Some(&self.outline)) {
                scene.objects[id] = pen;
                return;
            }
        }
    }

    /// Measure setback from the edge nearest the student using the rotated
    /// footprint. A narrow desk can still take a small pad. Reject oversize
    /// proposals at the ordinary polygon gate instead of shrinking the item.
    fn place(
        &self,
        scene: &mut IndoorManifest,
        seat: &Place,
        kind: ObjectKind,
        setback: f32,
        poses: impl IntoIterator<Item = (f32, f32)>,
        r: &mut ChaCha8Rng,
    ) -> Option<f32> {
        let size = sizing::loose(kind, r)?;
        let surface = self.support;
        let mut item = scene.candidate(kind, surface.position, size, surface.yaw, r);
        // The sizing sampler supplies one closed volume. Reserve both
        // leaves before collision checking or the renderer fits the open
        // spread sideways in the single-page envelope.
        if kind == ObjectKind::Notebook
            && literature::parameters_at(&item, scene.generator_version).opened
        {
            item.size.x *= 2.;
        }
        if matches!(kind, ObjectKind::Notebook | ObjectKind::Notepad) {
            item.interaction_target = Some(seat.id);
        }
        self.at_place(scene, seat, item, setback, poses)
    }

    fn at_place(
        &self,
        scene: &mut IndoorManifest,
        seat: &Place,
        mut item: IndoorObject,
        setback: f32,
        poses: impl IntoIterator<Item = (f32, f32)>,
    ) -> Option<f32> {
        let size = item.size;
        let surface = self.support;
        // Try the other hand with the same product, seed and dimensions.
        poses.into_iter().find_map(|(offset, angle)| {
            let yaw = seat.yaw + angle;
            let half = rotated_half(size.xz(), yaw - seat.edge_yaw);
            let inset = setback + half.y;
            let depth = (seat.position - seat.edge).dot(seat.outward) + inset;
            if depth <= 0. || (!self.group && inset + half.y > surface.size.z - 0.012) {
                return None;
            }
            let right = -seat.outward.perp();
            let shift = offset - depth * (seat.yaw - seat.edge_yaw).tan();
            let center = seat.edge + shift * right - inset * seat.outward;
            if center.distance_squared(seat.position) > MAX_DINING_REACH_M.powi(2) {
                return None;
            }
            item.position =
                surface
                    .transform()
                    .transform_point(Vec3::new(center.x, surface.size.y, center.y));
            item.yaw = surface.yaw + yaw;
            scene
                .admit_supported_prop_with_outline(surface, item.clone(), Some(&self.outline))
                .then_some(half.x)
        })
    }

    fn dress(&self, scene: &mut IndoorManifest, seat: &mut Place, digital: f32) {
        use ObjectKind::*;
        let mut r = stream(seat.seed, u64::from_le_bytes(*b"TakeNote"));
        let writing_hand = if r.random_bool(0.82) { 1. } else { -1. };
        let paper = if self.group {
            0.40 + 0.58 * self.amount
        } else {
            (0.32 + 0.64 * self.amount) * (1. - 0.24 * digital)
        };
        let reading = !seat.laptop && r.random_bool(f64::from(paper));
        if reading {
            let pad = if r.random_bool(0.57) {
                Notebook
            } else {
                Notepad
            };
            let offset = r.random_range(-0.090..0.059) * writing_hand;
            let angle = r.random_range(-0.37..0.28) * writing_hand;
            let setback = r.random_range(0.027..0.118);
            if let Some(half) = self.place(scene, seat, pad, setback, [(offset, angle)], &mut r) {
                seat.page = true;
                if r.random_bool(f64::from(0.33 + 0.55 * self.amount)) {
                    let x = offset + writing_hand * (half + r.random_range(0.038..0.099));
                    seat.pencil = self
                        .place(scene, seat, Pencil, setback, [(x, angle * 0.65)], &mut r)
                        .is_some();
                }
            }
        }
        let mut r = stream(seat.seed, u64::from_le_bytes(*b"SideItem"));
        if !r.random_bool(f64::from(if self.group {
            0.10 + 0.30 * self.amount
        } else {
            0.16 + 0.67 * self.amount
        })) {
            return;
        }
        let kind = if self.group {
            if r.random_bool(0.62) {
                WaterBottle
            } else {
                Phone
            }
        } else {
            match r.random_range(0..100) {
                0..=31 => Phone,
                32..=63 => WaterBottle,
                64..=77 => CoffeeCup,
                78..=87 => Headphones,
                88..=94 => SodaCan,
                _ => Mug,
            }
        };
        let side = if r.random_bool(0.66) {
            -writing_hand
        } else {
            writing_hand
        };
        let offset = if seat.laptop || reading {
            r.random_range(0.19..0.35)
        } else {
            r.random_range(0.028..0.32)
        };
        let setback = r.random_range(0.046..0.254);
        let angle = r.random_range(-0.92..0.92);
        self.place(
            scene,
            seat,
            kind,
            setback,
            [(side * offset, angle), (-side * offset, -angle)],
            &mut r,
        );
    }
}
