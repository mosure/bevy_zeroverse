//! Complete accepted activity areas when ordinary workstation repair exhausts.
use super::*;
use crate::scene::procedural_indoor::objects::{seating, standing_lamp};
use rand::seq::SliceRandom;

fn side_along(r: &mut ChaCha8Rng) -> [f32; 7] {
    let mut positions = std::array::from_fn(|i| i as f32 * 0.5 - 1.5 + r.random_range(-0.18..0.18));
    positions.shuffle(r);
    positions
}

impl IndoorManifest {
    pub(super) fn complete_lounge_groups(&mut self) {
        // Complete each seating area. A desk in a different activity zone is
        // not a usable surface for this sofa.
        let before = (self.objects.len(), self.rejected_placements);
        self.add_lounge_surfaces();
        // An unsuccessful, repeatable repair is a no-op on the manifest; do not
        // accumulate diagnostic counters when clients recheck a complete room.
        if self.objects.len() == before.0 {
            self.rejected_placements = before.1;
        }
    }

    /// Check population after perimeter/service furnishing has finished. An
    /// accepted activity surface can still have an incomplete seating/storage
    /// group and fail the unchanged furnishing minimum.
    pub(in crate::scene::procedural_indoor::layout) fn complete_underfilled_activity_groups(
        &mut self,
    ) {
        self.complete_empty_primary_work_area();
        self.complete_library_storage();
        self.complete_kitchen_waste();
        // Service pieces can meet the population minimum while every work or
        // coffee surface was rejected. Complete that activity independently of
        // the count, using the same supported-floor and collision checks.
        if self.main_furniture_count() < self.minimum_main_objects()
            || self.primary_activity_surface_missing()
        {
            self.add_lounge_surfaces();
            self.add_lounge_side_pieces();
            self.add_work_area_side_pieces();
            self.add_activity_side_storage();
            if self.layout.is_kitchen() && self.main_furniture_count() < self.minimum_main_objects()
            {
                self.park_service_cart();
            }
        }
    }

    // An island can reserve both ends of every counter. Look for parking
    // along a different wall, keeping the full working aisle and the sink's
    // floor level. Try the same cart at each site before accepting it.
    fn park_service_cart(&mut self) {
        let Some(sink) = self
            .objects
            .iter()
            .find(|o| !o.neighbor && o.kind == ObjectKind::KitchenSink)
        else {
            return;
        };
        let floor = sink.position.y;
        let mut r = stream(sink.seed, u64::from_le_bytes(*b"CartPark"));
        let mut walls = wall_runs::installation_walls(self);
        walls.shuffle(&mut r);
        let size = Vec3::new(
            r.random_range(0.40..0.54),
            r.random_range(0.71..0.88),
            r.random_range(0.31..0.42),
        );
        let mut cart = self.candidate(ObjectKind::MobileCart, Vec3::ZERO, size, 0., &mut r);
        let structure = PlacementStructure::new();
        let can_park = |cart: &IndoorObject| {
            (self.floor_height(cart.position.xz()) - floor).abs() < 0.001
                && self.placement_clear_with_structure(cart, 0.06, false, &structure)
        };
        for &(wall, span) in &walls {
            let half = (span - size.x) * 0.5 - 0.35;
            if half <= 0. {
                continue;
            }
            cart.yaw = wall.rotation.to_euler(EulerRot::YXZ).0 + r.random_range(-0.075..0.075);
            let depth = size.z * 0.5 + r.random_range(0.35..0.47);
            let mut sites = std::array::from_fn::<_, 9, _>(|i| i);
            sites.shuffle(&mut r);
            for i in sites {
                let x = half * ((i as f32 + r.random::<f32>()) * (2. / 9.) - 1.);
                cart.position = wall.transform_point(Vec3::new(x, 0., depth)).with_y(floor);
                if can_park(&cart) {
                    self.objects.push(cart);
                    return;
                }
            }
        }
        // Short returns may only admit a squarely parked cart. Check both
        // ends of the run with the same cart and full island clearance.
        for (wall, span) in walls {
            let half = (span - size.x) * 0.5 - 0.15;
            if half < 0. {
                continue;
            }
            cart.yaw = wall.rotation.to_euler(EulerRot::YXZ).0;
            for x in [0., half, -half, 0.5 * half, -0.5 * half] {
                cart.position = wall
                    .transform_point(Vec3::new(x, 0., 0.36 + size.z * 0.5))
                    .with_y(floor);
                if can_park(&cart) {
                    self.objects.push(cart);
                    return;
                }
            }
        }
    }

    // Extra kitchen units must not turn off waste storage simply by satisfying
    // the global furniture count. The washing task needs a nearby bin on its
    // own supported level, independently of dining chairs and islands.
    fn complete_kitchen_waste(&mut self) {
        let sinks: Vec<_> = self
            .objects
            .iter()
            .filter(|o| !o.neighbor && o.kind == ObjectKind::KitchenSink)
            .cloned()
            .collect();
        for sink in sinks {
            if self.objects.iter().any(|o| {
                !o.neighbor
                    && o.kind == ObjectKind::TrashCan
                    && (o.position.y - sink.position.y).abs() < 0.001
                    && o.position.distance(sink.position) < 2.0
            }) {
                continue;
            }
            let rejected = self.rejected_placements;
            let count = self.objects.len();
            let mut r = stream(sink.seed, 0x4b49_5443_4845_4e42);
            'search: for product in 0..3 {
                // Narrow supported strips can reject one product footprint.
                // Keep each sampled size fixed through its finite search; the
                // last product is a compact bin, not a squeezed existing mesh.
                let size = super::super::super::objects::containers::bins::dimensions(&mut r)
                    * if product == 2 { 0.66 } else { 0.88 };
                let phase = r.random_range(0.0..std::f32::consts::TAU);
                for band in 0..3 {
                    for sector in 0..16 {
                        let angle = phase
                            + std::f32::consts::TAU * sector as f32 / 16.
                            + r.random_range(-0.10..0.10);
                        let offset = Vec2::from_angle(angle)
                            * (sink.size.xz() * 0.5
                                + size.xz() * 0.5
                                + Vec2::splat(0.12 + band as f32 * 0.14));
                        let position = sink
                            .transform()
                            .transform_point(Vec3::new(offset.x, 0., offset.y));
                        // add() grounds on the actual floor, which may differ
                        // from the sink's level despite a nearby XZ position.
                        if (self.floor_height(position.xz()) - sink.position.y).abs() < 0.001
                            && position.distance(sink.position) < 1.9
                            && self
                                .add(
                                    ObjectKind::TrashCan,
                                    position,
                                    size,
                                    sink.yaw + angle,
                                    &mut r,
                                )
                                .is_some()
                        {
                            break 'search;
                        }
                    }
                }
            }
            // Rechecking a spatially constrained kitchen is idempotent.
            if self.objects.len() == count {
                self.rejected_placements = rejected;
            }
        }
    }

    pub(in crate::scene::procedural_indoor) fn primary_activity_surface_missing(&self) -> bool {
        !self.objects.iter().any(|o| {
            !o.neighbor
                && match o.kind {
                    ObjectKind::Desk | ObjectKind::Table | ObjectKind::CoffeeTable => true,
                    ObjectKind::KitchenCounter => self.layout.is_kitchen(),
                    ObjectKind::ReceptionDesk => self.layout == IndoorLayout::Reception,
                    ObjectKind::Workbench => self.layout == IndoorLayout::Workshop,
                    ObjectKind::ArtistEasel => self.layout == IndoorLayout::Studio,
                    _ => false,
                }
        })
    }

    // A moved entrance can reject the perimeter bookcase. Reuse admitted
    // storage first; adding another footprint can obstruct constrained rooms.
    fn complete_library_storage(&mut self) {
        if self.layout != IndoorLayout::Library
            || self.objects.iter().any(|o| {
                !o.neighbor && matches!(o.kind, ObjectKind::Bookcase | ObjectKind::LibraryStack)
            })
        {
            return;
        }
        if let Some(cabinet) = self
            .objects
            .iter_mut()
            .find(|o| !o.neighbor && o.kind == ObjectKind::Cabinet)
        {
            cabinet.kind = ObjectKind::Bookcase;
            return;
        }
        // Storage completes this activity even if chairs and other service
        // pieces already satisfy the generic population minimum.
        let Some(program) = &self.program else { return };
        let zones = program.zones.clone();
        let mut rng = stream(self.seed, 6134);
        let rejected = self.rejected_placements;
        for width in [0.8, 0.55] {
            let size = Vec3::new(width, 1.4, 0.32);
            for zone in &zones {
                for side in 0..4 {
                    for i in 0..12 {
                        let t = (i as f32 + 0.5) / 12.;
                        let (point, yaw) = zone_edge(zone.min, zone.max, side, t, 0.34);
                        if self
                            .add(
                                ObjectKind::Bookcase,
                                Vec3::new(point.x, 0., point.y),
                                size,
                                yaw,
                                &mut rng,
                            )
                            .is_some()
                        {
                            return;
                        }
                    }
                }
            }
        }
        self.rejected_placements = rejected;
    }

    fn add_activity_side_storage(&mut self) {
        if self.main_furniture_count() >= self.minimum_main_objects() {
            return;
        }
        let anchors: Vec<_> = self
            .objects
            .iter()
            .filter(|o| {
                !o.neighbor
                    && matches!(
                        o.kind,
                        ObjectKind::Sofa
                            | ObjectKind::Desk
                            | ObjectKind::Table
                            | ObjectKind::CoffeeTable
                            | ObjectKind::KitchenCounter
                            | ObjectKind::KitchenSink
                    )
            })
            .cloned()
            .collect();
        for anchor in anchors {
            for (kind, domain) in [(ObjectKind::TrashCan, 0_u64), (ObjectKind::SideTable, 1)] {
                if kind == ObjectKind::SideTable
                    && matches!(
                        anchor.kind,
                        ObjectKind::KitchenCounter | ObjectKind::KitchenSink
                    )
                {
                    continue;
                }
                if self.main_furniture_count() >= self.minimum_main_objects() {
                    return;
                }
                if self.objects.iter().any(|o| {
                    o.kind == kind
                        && !o.neighbor
                        && o.position.distance(anchor.position)
                            < anchor.size.xz().length() * 0.5 + 1.
                }) {
                    continue;
                }
                // An oversized first product must not exhaust recovery of an
                // otherwise usable activity area. Sample up to three products,
                // reserving a compact form for the last bounded attempt. Size
                // is immutable throughout each product's clearance search.
                let mut rng = stream(anchor.seed, 0x5349444553544f52 + domain);
                'product: for attempt in 0..3 {
                    let size = if kind == ObjectKind::TrashCan {
                        let mut size =
                            super::super::super::objects::containers::bins::dimensions(&mut rng);
                        if attempt == 2 {
                            let width = rng.random_range(0.23..0.31);
                            size = Vec3::new(
                                width,
                                width * rng.random_range(1.25..2.0),
                                width * rng.random_range(0.78..1.12),
                            );
                        }
                        size
                    } else {
                        Vec3::new(
                            if attempt == 2 {
                                rng.random_range(0.30..0.44)
                            } else {
                                rng.random_range(0.38..0.60)
                            },
                            rng.random_range(0.43..0.60),
                            if attempt == 2 {
                                rng.random_range(0.29..0.43)
                            } else {
                                rng.random_range(0.36..0.54)
                            },
                        )
                    };
                    let phase = rng.random_range(0.0..std::f32::consts::TAU);
                    for band in 0..3 {
                        let gap = 0.14 + band as f32 * 0.14 + rng.random_range(0.0..0.10);
                        for sector in 0..16 {
                            let angle = phase
                                + std::f32::consts::TAU * sector as f32 / 16.
                                + rng.random_range(-0.12..0.12);
                            let direction = Vec2::from_angle(angle);
                            let offset = direction
                                * (anchor.size.xz() * 0.5 + size.xz() * 0.5 + Vec2::splat(gap));
                            let p = anchor.position
                                + Quat::from_rotation_y(anchor.yaw)
                                    * Vec3::new(offset.x, 0., offset.y);
                            if self
                                .add(kind, p, size, anchor.yaw + angle, &mut rng)
                                .is_some()
                            {
                                break 'product;
                            }
                        }
                    }
                }
            }
        }
    }

    pub(in crate::scene::procedural_indoor::layout) fn main_furniture_count(&self) -> usize {
        self.objects
            .iter()
            .filter(|o| o.solid && !o.neighbor)
            .count()
    }

    fn add_work_area_side_pieces(&mut self) {
        if self.main_furniture_count() >= self.minimum_main_objects() {
            return;
        }
        let surfaces: Vec<_> = self
            .objects
            .iter()
            .filter(|o| {
                !o.neighbor
                    && o.solid
                    && matches!(
                        o.kind,
                        ObjectKind::Desk
                            | ObjectKind::Table
                            | ObjectKind::CoffeeTable
                            | ObjectKind::KitchenCounter
                            | ObjectKind::KitchenSink
                    )
            })
            .cloned()
            .collect();
        // A desk/chair pair can exhaust the usable floor around steps, portals
        // and columns. Compact storage or a reading lamp still completes an
        // existing activity area, rather than leaving the room underfilled.
        // A separate stream preserves the rest of the scene's sampled details.
        let mut rng = stream(self.seed, 6132);
        for surface in surfaces {
            let rotation = Quat::from_rotation_y(surface.yaw);
            let kitchen = matches!(
                surface.kind,
                ObjectKind::KitchenCounter | ObjectKind::KitchenSink
            );
            for (kind, size) in [
                (
                    if self.layout == IndoorLayout::Library {
                        ObjectKind::Bookcase
                    } else {
                        ObjectKind::Cabinet
                    },
                    Vec3::new(
                        rng.random_range(0.55..0.76),
                        rng.random_range(0.82..1.32),
                        rng.random_range(0.28..0.40),
                    ),
                ),
                if kitchen {
                    // Narrow kitchens can fit a service trolley alongside a
                    // cabinet even when there is no separate dining table.
                    (
                        ObjectKind::MobileCart,
                        Vec3::new(
                            rng.random_range(0.40..0.61),
                            rng.random_range(0.70..0.91),
                            rng.random_range(0.32..0.48),
                        ),
                    )
                } else {
                    (
                        ObjectKind::FloorLamp,
                        standing_lamp::dimensions(rng.random()),
                    )
                },
            ] {
                let yaw = if kind == ObjectKind::FloorLamp {
                    rng.random_range(-std::f32::consts::PI..std::f32::consts::PI)
                } else {
                    surface.yaw
                };
                for side in [-1., 1.] {
                    if self.main_furniture_count() >= self.minimum_main_objects() {
                        return;
                    }
                    // Small modular storage units can form a pair alongside
                    // an activity area; one reading lamp per side is enough.
                    let limit = if matches!(kind, ObjectKind::Cabinet | ObjectKind::Bookcase) {
                        2
                    } else {
                        1
                    };
                    let mut placed = 0;
                    'candidates: for band in 0..3 {
                        let gap = 0.14 + band as f32 * 0.15 + rng.random_range(0.0..0.08);
                        for along in side_along(&mut rng) {
                            let p = surface.position
                                + rotation
                                    * Vec3::new(
                                        side * ((surface.size.x + size.x) * 0.5 + gap),
                                        0.,
                                        along * surface.size.z * 0.5,
                                    );
                            if self.add(kind, p, size, yaw, &mut rng).is_some() {
                                if self.main_furniture_count() >= self.minimum_main_objects() {
                                    return;
                                }
                                placed += 1;
                                if placed == limit {
                                    break 'candidates;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn add_lounge_side_pieces(&mut self) {
        let sofas: Vec<_> = self
            .objects
            .iter()
            .filter(|o| !o.neighbor && o.solid && o.kind == ObjectKind::Sofa)
            .cloned()
            .collect();
        let mut rng = stream(self.seed, 6131);
        for sofa in sofas {
            let rotation = Quat::from_rotation_y(sofa.yaw);
            // A side table or reading lamp can complete an alcove where the
            // front is reserved for circulation, a pillar or floor transitions.
            // Each proposal uses the same supported-floor and clearance gates
            // as ordinary furniture; no existing objects are moved or removed.
            for (kind, size) in [
                (
                    ObjectKind::CoffeeTable,
                    Vec3::new(
                        rng.random_range(0.48..0.72),
                        rng.random_range(0.40..0.56),
                        rng.random_range(0.40..0.60),
                    ),
                ),
                (
                    ObjectKind::FloorLamp,
                    standing_lamp::dimensions(rng.random()),
                ),
            ] {
                let yaw = if kind == ObjectKind::FloorLamp {
                    rng.random_range(-std::f32::consts::PI..std::f32::consts::PI)
                } else {
                    sofa.yaw
                };
                for side in [-1., 1.] {
                    if self.main_furniture_count() >= self.minimum_main_objects() {
                        if !self.primary_activity_surface_missing() {
                            return;
                        }
                        if kind != ObjectKind::CoffeeTable {
                            // Keep trying surfaces at the remaining sofas;
                            // another lamp cannot complete this activity.
                            continue;
                        }
                    }
                    'candidates: for band in 0..3 {
                        let gap = 0.14 + band as f32 * 0.15 + rng.random_range(0.0..0.08);
                        for along in side_along(&mut rng) {
                            let p = sofa.position
                                + rotation
                                    * Vec3::new(
                                        side * ((sofa.size.x + size.x) * 0.5 + gap),
                                        0.,
                                        along * sofa.size.z * 0.5,
                                    );
                            if kind == ObjectKind::CoffeeTable
                                && self.generator_version >= SOCIAL_SPACE_VERSION
                                && (self.floor_height(p.xz()) - sofa.position.y).abs() > 0.01
                            {
                                continue;
                            }
                            if self.add(kind, p, size, yaw, &mut rng).is_some() {
                                break 'candidates;
                            }
                        }
                    }
                }
            }
        }
    }

    fn add_lounge_surfaces(&mut self) {
        let sofas: Vec<_> = self
            .objects
            .iter()
            .filter(|o| !o.neighbor && o.solid && o.kind == ObjectKind::Sofa)
            .cloned()
            .collect();
        for sofa in sofas {
            // Completing one sofa must not change the candidates for another
            // when the already-complete group is skipped on a later check.
            let mut rng = stream(sofa.seed, 6130);
            let rotation = Quat::from_rotation_y(sofa.yaw);
            if self
                .objects
                .iter()
                .any(|o| seating::places::has_table(&sofa, o))
            {
                continue;
            }
            // Search in sofa coordinates: negative Z is the front of the seat.
            // Smaller tables and off-centre placement fit compact alcoves while
            // retaining human-scale furniture, access gaps and floor support.
            'candidates: for width in [
                rng.random_range(0.95_f32..1.15),
                rng.random_range(0.70_f32..0.90),
            ] {
                let size = Vec3::new(
                    width.min(sofa.size.x * 0.8),
                    rng.random_range(0.34..0.48),
                    rng.random_range(0.40..0.60),
                );
                let lateral = (sofa.size.x - size.x) * 0.5;
                let mut offsets = std::array::from_fn::<_, 5, _>(|i| {
                    (i as f32 - 2.) * 0.42 + rng.random_range(-0.15..0.15)
                });
                offsets.shuffle(&mut rng);
                let yaw = sofa.yaw + rng.random_range(-0.12..0.12);
                for offset in offsets {
                    for band in 0..3 {
                        let gap = 0.30 + band as f32 * 0.15 + rng.random_range(0.0..0.12);
                        let p = sofa.position
                            + rotation
                                * Vec3::new(
                                    offset * lateral,
                                    0.0,
                                    -(sofa.size.z + size.z) * 0.5 - gap,
                                );
                        if self.generator_version >= SOCIAL_SPACE_VERSION
                            && (self.floor_height(p.xz()) - sofa.position.y).abs() > 0.01
                        {
                            continue;
                        }
                        if self
                            .add(ObjectKind::CoffeeTable, p, size, yaw, &mut rng)
                            .is_some()
                        {
                            break 'candidates;
                        }
                    }
                }
            }
        }
    }
}
