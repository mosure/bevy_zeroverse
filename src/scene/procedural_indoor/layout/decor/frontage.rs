//! A mechanically valid wall mount can still put a print behind a locker.
//! Consider the near face while choosing a site, independently of cameras.
use super::*;
use crate::scene::procedural_indoor::objects::standing_lamp;

const REACH_M: f32 = 0.75;

impl IndoorManifest {
    pub(in crate::scene::procedural_indoor::layout) fn blocked_front(
        &self,
        panel: &IndoorObject,
    ) -> bool {
        if self.generator_version < 500 || panel.neighbor || !needs_front(panel.kind) {
            return false;
        }
        let patch = Front::new(panel);
        self.objects
            .iter()
            .any(|o| solid_front(o.kind) && patch.blocked_by(o))
    }

    /// Try whole open spans before redrawing a screened installation. Keep
    /// relative offsets, frame choices and the height above the local floor.
    /// Only the scratch copy moves until *every* panel passes admission.
    pub(in crate::scene::procedural_indoor::layout) fn resite_panels(
        &self,
        walls: &[(Transform, f32)],
        structure: &[(Vec3, Vec3)],
        group: &mut [IndoorObject],
    ) -> bool {
        use crate::scene::procedural_indoor::objects::wall::mount_offset;
        let Some(first) = group.first() else {
            return false;
        };
        let across = first.transform().rotation * Vec3::X;
        let mut lo = Vec2::splat(f32::INFINITY);
        let mut hi = -lo;
        let mut depth = 0_f32;
        for panel in group.iter() {
            let x = across.dot(panel.position);
            let half = panel.size.x * 0.5;
            lo = lo.min(Vec2::new(x - half, panel.position.y));
            hi = hi.max(Vec2::new(x + half, panel.position.y + panel.size.y));
            depth = depth.max(panel.size.z);
        }
        let span = hi - lo;
        let center = (hi.x + lo.x) * 0.5;
        let mut runs = wall_runs::vacant(
            self,
            walls,
            structure,
            lo.y,
            span.y,
            REACH_M + depth + 0.01,
            span.x + 0.01,
        );
        if runs.is_empty() {
            return false;
        }
        // Weight by available centre positions, not the original wall length.
        for run in &mut runs {
            run.start += span.x * 0.5;
            run.length -= span.x;
        }
        let floor = self.floor_height(first.position.xz());
        let mut rng = stream(first.seed, u64::from_le_bytes(*b"Rehang  "));
        let mut trial = group.to_vec();
        for _ in 0..runs.len().min(3) {
            let free = runs.iter().map(|r| r.length).sum::<f32>();
            let (index, x) = wall_runs::locate(&runs, rng.random_range(0.0..free));
            // Do not retry a span where the ceiling or backing vetoed a site.
            let run = runs.swap_remove(index);
            let tf = walls[run.wall].0;
            let delta = self.floor_height(tf.transform_point(Vec3::X * x).xz()) - floor;
            let yaw = tf.rotation.to_euler(EulerRot::YXZ).0;
            let fits = group.iter().enumerate().all(|(i, old)| {
                let (placed, rest) = trial.split_at_mut(i);
                let panel = &mut rest[0];
                let Some(z) = mount_offset(old) else {
                    return false;
                };
                panel.yaw = yaw;
                panel.position = tf
                    .transform_point(Vec3::new(x + (across.dot(old.position) - center), 0., z))
                    .with_y(old.position.y + delta);
                let (a, b) = panel.bounds();
                a.y > self.floor_height(panel.position.xz()) + 0.12
                    && wall_runs::clear(self, structure, panel)
                    && !placed
                        .iter()
                        .map(IndoorObject::bounds)
                        .any(|(l, h)| a.cmplt(h + 0.025).all() && b.cmpgt(l - 0.025).all())
            });
            if fits {
                group.clone_from_slice(&trial);
                return true;
            }
        }
        false
    }

    /// Small works and reference stock arrive after wall installations.
    /// Check the reverse order as well, including art resting on the shelf.
    pub(in crate::scene::procedural_indoor::layout) fn hides_installed_work(
        &self,
        item: &IndoorObject,
    ) -> bool {
        if self.generator_version < 500 || item.neighbor || !solid_front(item.kind) {
            return false;
        }
        self.objects.iter().any(|o| {
            !o.neighbor
                && needs_front(o.kind)
                && o.kind != ObjectKind::WallShelf
                && o.position.y < item.position.y + item.size.y
                && o.position.y + o.size.y > item.position.y
                && Front::new(o).blocked_by(item)
        })
    }
}

fn needs_front(kind: ObjectKind) -> bool {
    use ObjectKind::*;
    matches!(
        kind,
        WallArt
            | Clock
            | Whiteboard
            | WallShelf
            | NoticeBoard
            | PlantingBed
            | Display
            | ProjectionScreen
            | FirePullStation
            | FireExtinguisher
    )
}

// Do not treat open chair backs, lamp stems, people or foliage as solid boxes.
fn solid_front(kind: ObjectKind) -> bool {
    use ObjectKind::*;
    matches!(
        kind,
        Cabinet
            | Bookcase
            | DrawerUnit
            | LibraryStack
            | Locker
            | Pantry
            | KitchenCupboard
            | KitchenSink
            | KitchenCounter
            | Refrigerator
            | Oven
            | Range
            | Dishwasher
            | Microwave
            | Elevator
            | RoomDivider
            | TeachingBoard
            | DisplayCase
            | GroceryDisplay
            | ExhibitionPanel
            | FittingRoom
            | ReceptionDesk
            | Banquette
            | Sofa
            | TrashCan
            | FloorLamp
            | ExtractionHood
            | WashingMachine
            | TumbleDryer
            | DrinkDispenser
            | EspressoMachine
            | CoffeeMaker
            | Monitor
            | Speaker
            | DocumentTray
            | DeskOrganizer
            | Books
            | StorageBox
            | WallArt
    )
}

struct Front<'a> {
    panel: &'a IndoorObject,
    normal: Vec3,
    origin: Vec3,
    area: f32,
}

impl<'a> Front<'a> {
    fn new(panel: &'a IndoorObject) -> Self {
        use ObjectKind::*;
        let normal = panel.transform().rotation * Vec3::Z;
        let origin = panel.position + normal * (panel.size.z * 0.5);
        let threshold = if matches!(
            panel.kind,
            WallShelf | Whiteboard | NoticeBoard | Display | ProjectionScreen
        ) {
            0.18
        } else {
            0.32
        };
        Self {
            panel,
            normal,
            origin,
            area: threshold * panel.size.x * panel.size.y,
        }
    }

    fn blocked_by(&self, o: &IndoorObject) -> bool {
        let Self {
            panel,
            normal,
            origin,
            area,
        } = *self;
        if o.neighbor || o.id == panel.id {
            return false;
        }
        let height =
            (origin.y + panel.size.y).min(o.position.y + o.size.y) - origin.y.max(o.position.y);
        if height * panel.size.x <= area {
            return false;
        }
        let center = o.position - origin;
        let depth = center.dot(normal);
        let radius = (o.size.x + o.size.z) * 0.5;
        if depth + radius <= 0. || depth - radius >= REACH_M {
            return false;
        }
        let x = center.x * normal.z - center.z * normal.x;
        if x.abs() >= radius + panel.size.x * 0.5 {
            return false;
        }
        if o.kind == ObjectKind::FloorLamp {
            if standing_lamp::path::applies(o) {
                return false;
            }
            let lamp = standing_lamp::parameters(o);
            if lamp.shade.shape > 3 {
                return false; // Open wire guard.
            }
            let (base, radius) = lamp.shade_base(o.size);
            let center = o.transform().transform_point(base) - origin;
            let height = (center.y + lamp.shade_height).min(panel.size.y) - center.y.max(0.);
            if height <= 0. {
                return false;
            }
            // Clip the shade disc against the front band. The thin stem
            // remains available in front of lower items on the wall.
            let radius = radius * lamp.shade_taper.max(1.);
            let z = center.dot(normal);
            let near = z - z.clamp(0., REACH_M);
            let half = (radius * radius - near * near).max(0.).sqrt();
            let x = center.x * normal.z - center.z * normal.x;
            let w = panel.size.x * 0.5;
            return ((x + half).min(w) - (x - half).max(-w)) * height > area;
        }
        let (s, c) = (o.yaw - panel.yaw).sin_cos();
        let u = Vec2::new(c, -s) * (o.size.x * 0.5);
        let v = Vec2::new(s, c) * (o.size.z * 0.5);
        let p = Vec2::new(x, depth);
        projected_width([p - u - v, p + u - v, p + u + v, p - u + v], panel.size.x) * height > area
    }
}

/// Project only the part of the footprint in front of the panel and inside
/// arm's reach. A rotated cabinet can just graze this band at one corner.
fn projected_width(corners: [Vec2; 4], width: f32) -> f32 {
    let mut left = width * 0.5;
    let mut right = -left;
    let mut include = |x: f32| {
        left = left.min(x);
        right = right.max(x);
    };
    let mut a = corners[3];
    for b in corners {
        if (0. ..=REACH_M).contains(&b.y) {
            include(b.x);
        }
        for z in [0., REACH_M] {
            if a.y.min(b.y) < z && a.y.max(b.y) > z {
                include(a.x.lerp(b.x, (z - a.y) / (b.y - a.y)));
            }
        }
        a = b;
    }
    (right.min(width * 0.5) - left.max(-width * 0.5)).max(0.)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::objects::audit;

    #[test]
    fn wall_siting_leaves_incidental_occlusion_but_respects_full_height_furniture() {
        let mut room =
            IndoorManifest::generate_with_humans(21, IndoorLayout::Mixed, 0.55, 0, 0.).unwrap();
        let mut panel = audit::fixture(ObjectKind::WallArt, 9);
        panel.position = Vec3::new(-1.3, 0.7, 1.1);
        panel.size = Vec3::new(1., 1., 0.04);
        panel.id = 1;
        let mut o = audit::fixture(ObjectKind::Bookcase, 4);
        o.size = Vec3::new(1., 1.82, 0.36);
        o.id = 0;
        room.objects = vec![o];
        for yaw in [0., -1.369, 1.984, std::f32::consts::PI] {
            panel.yaw = yaw;
            let place = |x, z| panel.transform().transform_point(Vec3::new(x, -0.7, z));
            room.objects[0].yaw = yaw + 0.07;
            for (x, z, hidden) in [
                (0., 0.29, true),
                (0.35, 0.4, true),
                (0.91, 0.4, false),
                (0., -0.35, false),
                (0., 1., false),
            ] {
                room.objects[0].position = place(x, z);
                assert_eq!(room.blocked_front(&panel), hidden);
            }
            room.objects[0].position = place(0., 0.3);
            room.objects[0].kind = ObjectKind::Plant;
            assert!(!room.blocked_front(&panel));
            room.objects[0].kind = ObjectKind::Bookcase;
            room.objects[0].position = place(0.75, 0.3);
            assert!(!room.blocked_front(&panel));
            panel.kind = ObjectKind::Whiteboard;
            assert!(room.blocked_front(&panel));
            panel.kind = ObjectKind::WallArt;
        }
    }

    #[test]
    fn late_stock_must_also_respect_an_existing_print() {
        let mut room =
            IndoorManifest::generate_with_humans(86, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
        let mut artwork = audit::fixture(ObjectKind::WallArt, 5);
        artwork.size = Vec3::new(0.31, 0.25, 0.035);
        artwork.id = 0;
        let mut stock = audit::fixture(ObjectKind::Books, 94);
        stock.size = Vec3::new(0.22, 0.32, 0.24);
        stock.id = 1;
        stock.position = artwork.transform().transform_point(Vec3::Z * 0.45);
        room.objects = vec![artwork.clone()];
        assert!(room.hides_installed_work(&stock));
        room.objects[0].kind = ObjectKind::WallShelf;
        assert!(!room.hides_installed_work(&stock));
        room.objects = vec![stock];
        assert!(room.blocked_front(&artwork));
        room.generator_version = 499;
        assert!(!room.blocked_front(&artwork));
    }

    #[test]
    fn oblique_corner_counts_only_inside_the_near_band() {
        let diamond = [
            Vec2::new(0., REACH_M - 0.1),
            Vec2::new(0.4, REACH_M + 0.3),
            Vec2::new(0., REACH_M + 0.7),
            Vec2::new(-0.4, REACH_M + 0.3),
        ];
        assert!((projected_width(diamond, 1.) - 0.2).abs() < 1e-6);
        assert!((projected_width(diamond, 0.11) - 0.11).abs() < 1e-6);
        assert_eq!(projected_width(diamond.map(|p| p + Vec2::X), 1.), 0.);
    }

    #[test]
    fn a_lampshade_can_hide_a_clock_while_its_stem_leaves_a_print_visible() {
        let mut clock = audit::fixture(ObjectKind::Clock, 3);
        clock.id = 0;
        clock.size = Vec3::new(0.22, 0.22, 0.035);
        let mut lamp = (0..64)
            .map(|s| audit::fixture(ObjectKind::FloorLamp, s))
            .find(|o| {
                let p = standing_lamp::parameters(o);
                p.shade.shape < 3 && p.shade_height >= 0.22
            })
            .unwrap();
        lamp.id = 1;
        lamp.size = Vec3::new(0.50, 1.92, 0.50);
        lamp.position = Vec3::Z * 0.53;
        let p = standing_lamp::parameters(&lamp);
        let (base, _) = p.shade_base(lamp.size);
        clock.position = lamp.transform().transform_point(base).with_z(0.);
        assert!(Front::new(&clock).blocked_by(&lamp));
        clock.position.y -= 0.4;
        assert!(!Front::new(&clock).blocked_by(&lamp));
    }

    #[test]
    fn a_screened_installation_moves_as_one_group_or_leaves_no_partial_edit() {
        let mut room =
            IndoorManifest::generate_with_humans(17, IndoorLayout::Conference, 0.7, 0, 0.).unwrap();
        room.room_size = Vec3::new(12., 4., 12.);
        room.envelope = None;
        room.exterior = None;
        room.program = None;
        room.ceiling_installation = None;
        let walls = wall_runs::installation_walls(&room);
        let wall = walls[0].0;
        let yaw = wall.rotation.to_euler(EulerRot::YXZ).0;
        let mut bank = audit::fixture(ObjectKind::Locker, 1);
        bank.position = wall.transform_point(Vec3::new(0., 0., 0.46));
        bank.size = Vec3::new(1.26, 2.48, 0.34);
        bank.id = 0;
        bank.yaw = yaw;
        room.objects = vec![bank];
        let original = std::array::from_fn::<_, 3, _>(|i| {
            let mut panel = audit::fixture(ObjectKind::WallArt, 73 + i as u64);
            panel.id = i + 1;
            panel.solid = false;
            panel.size = Vec3::new(0.32, 0.47 + i as f32 * 0.13, 0.035);
            panel.position = wall.transform_point(Vec3::new(
                (i as f32 - 1.) * 0.47,
                1.3 - 0.08 * i as f32,
                0.0185,
            ));
            panel.yaw = yaw;
            panel
        });
        assert!(original.iter().all(|o| room.blocked_front(o)));
        let mut trial = original.clone();
        let blocked = [(Vec3::splat(-20.), Vec3::splat(20.))];
        assert!(!room.resite_panels(&walls, &blocked, &mut trial));
        assert_eq!(trial, original);
        assert!(room.resite_panels(&walls, &[], &mut trial));
        let mut replay = original.clone();
        assert!(room.resite_panels(&walls, &[], &mut replay));
        assert_eq!(replay, trial);
        for (before, after) in original.iter().zip(&trial) {
            assert!(wall_runs::clear(&room, &[], after));
            assert_eq!(
                (before.seed, before.size, before.id),
                (after.seed, after.size, after.id)
            );
            assert_eq!(after.yaw, trial[0].yaw);
            let relative = |a: &IndoorObject, b: &IndoorObject| {
                a.transform().rotation.inverse() * (b.position - a.position)
            };
            assert!(relative(&original[0], before).distance(relative(&trial[0], after)) < 0.00001);
        }
    }

    #[test]
    fn another_wall_keeps_the_drawn_print_and_frame_when_the_first_site_is_hidden() {
        let mut scene =
            IndoorManifest::generate_with_humans(17, IndoorLayout::Conference, 0.7, 0, 0.).unwrap();
        scene.room_size = Vec3::new(12., 4., 12.);
        scene.envelope = None;
        scene.program = None;
        scene.ceiling_installation = None;
        let mut tried = 0;
        let mut recovered = 0;
        for seed in 0..192 {
            scene.seed = seed;
            scene.objects.clear();
            scene.wall_decoration_kind(ObjectKind::WallArt);
            let Some(first) = scene.objects.first().cloned() else {
                continue;
            };
            let mut bank = audit::fixture(ObjectKind::Locker, 8);
            bank.id = 0;
            bank.size = Vec3::new(first.size.x + 0.1, 2.65, 0.3);
            bank.position = first.transform().transform_point(Vec3::Z * 0.49).with_y(0.);
            bank.yaw = first.yaw;
            scene.objects = vec![bank];
            scene.wall_decoration_kind(ObjectKind::WallArt);
            tried += 1;
            for panel in &scene.objects[1..] {
                assert!(!scene.blocked_front(panel));
                if panel.seed == first.seed {
                    assert_eq!(panel.size, first.size);
                    assert_eq!(panel.variant, first.variant);
                    assert_ne!(panel.position, first.position);
                    recovered += 1;
                }
            }
        }
        assert!(tried >= 10 && recovered * 2 > tried, "{recovered}/{tried}");
    }
}
