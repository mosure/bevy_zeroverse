//! Surface dressing keeps density decisions separate from physical admission.
use super::super::items::{self, composition};
use super::*;
use std::f32::consts::{FRAC_PI_2, PI};

mod dining;
#[cfg(test)]
mod dining_tests;
mod inventory;
#[cfg(all(test, not(target_arch = "wasm32")))]
mod optical;

struct SurfaceBudget {
    counts: [u8; ObjectKind::COUNT],
    items: usize,
    chairs: usize,
    pad: Option<usize>,
    area: f32,
    limit: f32,
    count_limit: usize,
    drinks: usize,
    drink_limit: usize,
}

fn is_drink(kind: ObjectKind) -> bool {
    matches!(
        kind,
        ObjectKind::Mug
            | ObjectKind::CoffeeCup
            | ObjectKind::WaterBottle
            | ObjectKind::SodaCan
            | ObjectKind::DrinkingGlass
    )
}

impl SurfaceBudget {
    fn on_table(
        scene: &IndoorManifest,
        support: &IndoorObject,
        composition: &composition::ClutterProgram,
    ) -> Self {
        let mut budget = Self {
            counts: [0; ObjectKind::COUNT],
            items: 0,
            chairs: 0,
            pad: None,
            area: 0.,
            limit: composition.target_coverage * support.size.x * support.size.z,
            count_limit: composition.target_items,
            drinks: 0,
            drink_limit: usize::MAX,
        };
        for o in &scene.objects {
            if o.support == Some(support.id) && o.kind != ObjectKind::Cable {
                budget.record(o);
            } else if o.kind == ObjectKind::Chair && o.interaction_target == Some(support.id) {
                budget.chairs += 1;
            }
        }
        budget
    }

    fn full(&self) -> bool {
        self.items >= self.count_limit || self.area >= self.limit
    }

    fn count(&self, kind: ObjectKind) -> usize {
        self.counts[kind as usize] as usize
    }

    fn record(&mut self, o: &IndoorObject) {
        let count = &mut self.counts[o.kind as usize];
        *count = count.saturating_add(1);
        self.items += 1;
        self.area += o.size.x * o.size.z;
        self.drinks += usize::from(is_drink(o.kind));
        if matches!(o.kind, ObjectKind::Notebook | ObjectKind::Notepad) {
            self.pad = Some(o.id);
        }
    }

    fn permits(&self, kind: ObjectKind) -> bool {
        !is_drink(kind) || self.drinks < self.drink_limit
    }
}

impl IndoorManifest {
    pub(super) fn scatter_clutter(&mut self) {
        let surfaces: Vec<_> = self
            .objects
            .iter()
            .filter(|o| {
                // Each student place receives its own study materials and personal effects.
                !self.is_lecture_desk(o)
                    && !super::super::objects::tables::is_classroom_table(o)
                    && matches!(
                        o.kind,
                        ObjectKind::Desk
                            | ObjectKind::Table
                            | ObjectKind::CoffeeTable
                            | ObjectKind::SideTable
                            | ObjectKind::Cabinet
                            | ObjectKind::MobileCart
                            | ObjectKind::DrawerUnit
                            | ObjectKind::WallShelf
                    )
            })
            .cloned()
            .collect();
        for support in surfaces {
            self.dress_loose_surface(&support);
        }
    }

    fn dress_loose_surface(&mut self, support: &IndoorObject) {
        if self.density == 0.
            || (items::distribution::is_table(support.kind) && !self.clutter.active(support.seed))
        {
            return;
        }
        let program = items::parameters(self, support);
        let composition = composition::with_program(self, support, &program);
        // Collect only this top once; don't repeatedly scan the whole room for
        // singleton counts or occupied area. The physical gate remains shared.
        if composition.target_items == 0 {
            return;
        }
        let mut budget = SurfaceBudget::on_table(self, support, &composition);
        if budget.full() {
            return;
        }
        let mut rng = stream(support.seed, 5510);
        let outline = std::cell::OnceCell::new();
        let inventory = inventory::Inventory::sample(support, budget.chairs);
        let mut service = self.table_service(support);
        if let Some(service) = &mut service {
            self.dress_meal(support, &composition, &mut budget, service, &outline);
        } else if items::distribution::is_table(support.kind) {
            budget.drink_limit = inventory.drinks;
        }
        for _ in 0..composition.max_attempts {
            if budget.full() {
                break;
            }
            let cluster = composition.cluster(&mut rng);
            let (mut kind, mut size) = program.clustered_item(cluster.task, support, &mut rng);
            if service.is_some()
                && !matches!(
                    kind,
                    ObjectKind::Mug
                        | ObjectKind::CoffeeCup
                        | ObjectKind::WaterBottle
                        | ObjectKind::SodaCan
                        | ObjectKind::Bowl
                        | ObjectKind::Vase
                        | ObjectKind::Plant
                        | ObjectKind::Phone
                        | ObjectKind::TissueBox
                        | ObjectKind::Notebook
                        | ObjectKind::Bag
                )
            {
                (kind, size) = decor::drink(&mut rng);
            }
            // A saturated cluster can still draw from this surface's other
            // tasks. No extra geometry trials, and no substitutions at meals.
            let available =
                |kind| budget.permits(kind) && inventory.permits(kind, budget.count(kind));
            if !available(kind) {
                if service.is_some() {
                    continue;
                }
                let Some(other) = (0..2)
                    .map(|_| program.item(support, &mut rng))
                    .find(|&(k, _)| available(k))
                else {
                    continue;
                };
                (kind, size) = other;
            }
            let mut glass = None;
            if is_drink(kind) {
                glass = service.as_mut().and_then(dining::TableService::offer_glass);
                if let Some(sku) = glass {
                    kind = ObjectKind::DrinkingGlass;
                    size = sku.size;
                    if budget.area + size.x * size.z > budget.limit {
                        continue;
                    }
                }
            }
            let paired = budget
                .pad
                .filter(|_| kind == ObjectKind::Pencil && rng.random_bool(0.58))
                .and_then(|id| {
                    composition.beside_pad(
                        support,
                        &self.objects[id],
                        size,
                        program.handedness,
                        &mut rng,
                    )
                });
            let Some((offset, yaw)) = paired.or_else(|| {
                composition.proposal(cluster, support, size, program.alignment, &mut rng)
            }) else {
                continue;
            };
            let world = support
                .transform()
                .transform_point(offset + Vec3::Y * support.size.y);
            if budget.count(kind) > 0 && !inventory.separated(self, support, kind, world) {
                continue;
            }
            let mut prop = self.candidate(kind, world, size, support.yaw + yaw, &mut rng);
            if let Some(sku) = glass {
                sku.apply(&mut prop);
            }
            let top = support.kind.has_table_outline().then(|| {
                outline
                    .get_or_init(|| super::super::objects::tables::outline(support))
                    .as_slice()
            });
            if self.admit_supported_prop_with_outline(support, prop, top) {
                budget.record(self.objects.last().unwrap());
                if paired.is_some() {
                    budget.pad = None;
                }
            }
        }
    }

    pub(super) fn conference_props(&mut self, surface: &IndoorObject, rng: &mut ChaCha8Rng) {
        if !self.clutter.active(surface.seed) {
            return;
        }
        let inverse = surface.transform().compute_affine().inverse();
        let seats: Vec<_> = self
            .objects
            .iter()
            .filter(|o| o.kind == ObjectKind::Chair && o.interaction_target == Some(surface.id))
            .map(|o| inverse.transform_point3(o.position))
            .collect();
        let program = items::parameters(self, surface);
        let activity =
            (self.domain().map_or(0.5, |d| d.clutter) * self.density * program.occupancy)
                .clamp(0., 1.);
        let has_seats = !seats.is_empty();
        for seat in seats {
            // Keep each user's belongings near that seat. No whole-table
            // mirroring, fixed centre pair, or identical inventory per attendee.
            if !rng.random_bool((0.12 + 0.84 * activity) as f64) {
                continue;
            }
            let side = seat.x.abs() / surface.size.x > seat.z.abs() / surface.size.z;
            let yaw = if side {
                seat.x.signum() * FRAC_PI_2
            } else if seat.z > 0. {
                0.
            } else {
                PI
            };
            let orientation = Quat::from_rotation_y(yaw);
            let inset = rng.random_range(0.22..0.34);
            let limit = (surface.size.xz() * 0.5 - Vec2::splat(inset)).max(Vec2::ZERO);
            let center = seat.xz().clamp(-limit, limit);
            let center = Vec3::new(center.x, 0., center.y)
                + orientation * Vec3::new(rng.random_range(-0.075..0.075), 0., 0.);
            let place =
                |scene: &mut Self, kind, size, local: Vec3, rotation: f32, rng: &mut ChaCha8Rng| {
                    let offset = center + orientation * local;
                    scene.supported_prop(surface, kind, offset, size, yaw + rotation, rng);
                };
            if !matches!(self.layout, IndoorLayout::Breakroom)
                && rng.random_bool((0.20 + 0.42 * program.task_weights[0]) as f64)
            {
                place(
                    self,
                    ObjectKind::Laptop,
                    Vec3::new(
                        rng.random_range(0.27..0.42),
                        rng.random_range(0.23..0.32),
                        rng.random_range(0.30..0.38),
                    ),
                    Vec3::ZERO,
                    rng.random_range(-0.16..0.16),
                    rng,
                );
            }
            let handed = if rng.random_bool(0.5) { -1. } else { 1. };
            if rng.random_bool(0.70) {
                let kind = if rng.random_bool(0.5) {
                    ObjectKind::Notepad
                } else {
                    ObjectKind::Notebook
                };
                let size = items::sizing::loose(kind, rng).unwrap();
                place(
                    self,
                    kind,
                    size,
                    Vec3::new(
                        -handed * rng.random_range(0.18..0.33),
                        0.,
                        rng.random_range(-0.08..0.06),
                    ),
                    rng.random_range(-0.65..0.65),
                    rng,
                );
            }
            if rng.random_bool(0.72) {
                let (kind, size) = decor::drink(rng);
                place(
                    self,
                    kind,
                    size,
                    Vec3::new(
                        handed * rng.random_range(0.14..0.34),
                        0.,
                        rng.random_range(-0.16..0.03),
                    ),
                    rng.random_range(-PI..PI),
                    rng,
                );
            }
            if rng.random_bool(0.42) {
                let kind = if rng.random_bool(0.56) {
                    ObjectKind::Pencil
                } else {
                    ObjectKind::Phone
                };
                let size = items::sizing::loose(kind, rng).unwrap();
                place(
                    self,
                    kind,
                    size,
                    Vec3::new(
                        rng.random_range(-0.27..0.27),
                        0.,
                        rng.random_range(-0.13..0.10),
                    ),
                    rng.random_range(-1.3..1.3),
                    rng,
                );
            }
        }
        if has_seats && rng.random_bool((0.12 + activity * 0.38) as f64) {
            let size = items::sizing::loose(ObjectKind::Microphone, rng).unwrap();
            self.supported_prop(
                surface,
                ObjectKind::Microphone,
                Vec3::new(
                    rng.random_range(-0.15..0.15) * surface.size.x,
                    0.,
                    rng.random_range(-0.20..0.20) * surface.size.z,
                ),
                size,
                rng.random_range(-PI..PI),
                rng,
            );
        }
    }
}
#[cfg(test)]
mod tests;
