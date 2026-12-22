//! Fit a staff tea point on a real wall section. A counter can stand alone or
//! share its work plane with a sink and/or have a cold store at either end.
use super::*;
use crate::scene::procedural_indoor::objects::kitchen;
use std::f32::consts::PI;

/// The mounting intervals exclude actual openings. A partition can also
/// support a run if the adjacent bay has no suitable exterior frontage.
fn pantry_walls(scene: &IndoorManifest, zone: &Zone) -> Vec<(Transform, f32)> {
    let walls = wall_runs::installation_walls(scene);
    let mut spans = Vec::new();
    let mut offer = |tf: Transform, mut lo: f32, mut hi: f32| {
        let x = (tf.rotation * Vec3::X).xz();
        let p = tf.transform_point(Vec3::Z * 0.30).xz();
        for axis in 0..2 {
            if x[axis].abs() < 1e-5 {
                if !(zone.min[axis]..=zone.max[axis]).contains(&p[axis]) {
                    return;
                }
            } else {
                let a = (zone.min[axis] - p[axis]) / x[axis];
                let b = (zone.max[axis] - p[axis]) / x[axis];
                lo = lo.max(a.min(b));
                hi = hi.min(a.max(b));
            }
        }
        if hi - lo > 0.78 {
            let mid = tf.transform_point(Vec3::X * (0.5 * (lo + hi)));
            spans.push((tf.with_translation(mid), hi - lo));
        }
    };
    for run in wall_runs::courses(scene, &walls, 1.05, 1.05, 0.12) {
        offer(walls[run.wall].0, run.start, run.start + run.length);
    }
    if let Some(program) = &scene.program {
        for wall in &program.partitions {
            if wall.glazing_fraction > 0. {
                continue;
            }
            let yaw = if wall.axis == 0 { FRAC_PI_2 } else { 0. };
            for (lo, hi) in wall.spans() {
                let half = (hi - lo) * 0.5 - 0.13;
                let middle = wall.position((lo + hi) * 0.5, 0.);
                for facing in [yaw, yaw + PI] {
                    let rotation = Quat::from_rotation_y(facing);
                    let point = middle + rotation * Vec3::Z * (wall.thickness * 0.5);
                    offer(
                        Transform::from_translation(point).with_rotation(rotation),
                        -half,
                        half,
                    );
                }
            }
        }
    }
    spans
}

impl IndoorManifest {
    pub(in super::super) fn fit_staff_pantry(&mut self, zones: &[Zone]) {
        let staff = zones.iter().any(|z| z.activity == IndoorLayout::Breakroom);
        // One shared point can serve several seating groups. Open-plan work
        // and lounge areas sometimes have refreshments without a separate room.
        let mut r = stream(self.seed, u64::from_le_bytes(*b"Pantry  "));
        let chance = if staff {
            if self.layout == IndoorLayout::Breakroom {
                0.88
            } else {
                0.72
            }
        } else {
            match self.layout {
                IndoorLayout::Lounge => 0.26,
                IndoorLayout::Coworking => 0.18,
                _ => return,
            }
        };
        if !r.random_bool(chance) {
            return;
        }
        let mut sites: Vec<_> = zones
            .iter()
            .filter(|z| {
                if staff {
                    z.activity == IndoorLayout::Breakroom
                } else {
                    matches!(z.activity, IndoorLayout::Lounge | IndoorLayout::Coworking)
                }
            })
            .collect();
        sites.shuffle(&mut r);
        let units = self.pantry_units(staff);
        let gap = r.random_range(0.012..0.023);
        let setback = r.random_range(0.062..0.12);
        let structure = PlacementStructure::new();
        for zone in sites {
            let mut spans = pantry_walls(self, zone);
            spans.shuffle(&mut r);
            // Drop optional units on tight walls. Never split up the two
            // lengths of worktop by putting a refrigerator in the middle.
            for count in (1..=units.len()).rev() {
                let mut row: Vec<_> = units[..count].iter().collect();
                row.sort_by_key(|o| o.kind == ObjectKind::Refrigerator);
                if count == 3 && r.random_bool(0.5) {
                    row.swap(0, 1);
                }
                if r.random_bool(0.5) {
                    row.reverse();
                }
                let width = row.iter().map(|o| o.size.x).sum::<f32>() + (count - 1) as f32 * gap;
                for &(wall, span) in spans
                    .iter()
                    .filter(|(_, span)| *span > width + 0.08)
                    .take(6)
                {
                    let free = span - width - 0.08;
                    let phase = r.random::<f32>();
                    for attempt in 0..3 {
                        let u = (phase + attempt as f32 / 3.).fract();
                        let x = -0.5 * width + free * (u - 0.5);
                        let start =
                            wall.with_translation(wall.transform_point(Vec3::new(x, 0., setback)));
                        if let Some(id) = self.install_pantry(zone, &row, start, gap, &structure) {
                            self.stock_staff_counter(&self.objects[id].clone());
                            return;
                        }
                    }
                }
            }
        }
    }

    fn pantry_units(&self, staff: bool) -> Vec<IndoorObject> {
        let mut stock = stream(self.seed, u64::from_le_bytes(*b"TeaStock"));
        let height = stock.random_range(0.86..0.94);
        let mut kinds = vec![ObjectKind::KitchenCounter];
        if stock.random_bool(if staff { 0.56 } else { 0.26 }) {
            kinds.push(ObjectKind::Refrigerator);
        }
        if stock.random_bool(if staff { 0.58 } else { 0.32 }) {
            kinds.push(ObjectKind::KitchenSink);
        }
        kinds[1..].shuffle(&mut stock);
        let mut trim = stream(self.seed, u64::from_le_bytes(*b"Cupboard"));
        let depth = trim.random_range(0.64..0.78);
        let finish = trim.random_bool(0.82).then(|| trim.random());
        let closed = trim.random_range(0.55..0.96);
        kinds
            .into_iter()
            .map(|kind| {
                let seed = stock.random();
                let mut o = self.candidate(
                    kind,
                    Vec3::ZERO,
                    kitchen::dimensions(kind, seed),
                    0.,
                    &mut stock,
                );
                o.seed = seed;
                kitchen::align_worktop(&mut o, height);
                if kind == ObjectKind::KitchenCounter {
                    kitchen::resize_width(&mut o, stock.random_range(0.86..1.85));
                }
                if kind != ObjectKind::Refrigerator {
                    o.finish_seed = finish;
                }
                kitchen::fit_staff_unit(&mut o, depth, trim.random_bool(closed));
                o
            })
            .collect()
    }

    /// Commit only a complete row on a continuous floor with an unobstructed
    /// approach. The same placement oracle protects this aisle in later passes.
    fn install_pantry(
        &mut self,
        zone: &Zone,
        row: &[&IndoorObject],
        start: Transform,
        gap: f32,
        structure: &PlacementStructure,
    ) -> Option<usize> {
        let first = self.objects.len();
        let yaw = start.rotation.to_euler(EulerRot::YXZ).0;
        let mut x = 0.;
        let mut counter = first;
        for &unit in row {
            let mut o = unit.clone();
            o.id = self.objects.len();
            o.yaw = yaw;
            let p = start.transform_point(Vec3::new(x + o.size.x * 0.5, 0., o.size.z * 0.5));
            o.position = p.with_y(self.floor_height(p.xz()));
            let (lo, hi) = access::bounds(&o);
            if lo.xz().cmplt(zone.min).any()
                || hi.xz().cmpgt(zone.max).any()
                || self
                    .objects
                    .get(first)
                    .is_some_and(|other| (other.position.y - o.position.y).abs() > 0.001)
                || !self.placement_clear_with_structure(&o, 0.01, false, structure)
            {
                self.rejected_placements += 1;
                self.objects.truncate(first);
                return None;
            }
            if o.kind == ObjectKind::KitchenCounter {
                counter = o.id;
            }
            x += o.size.x + gap;
            self.objects.push(o);
        }
        Some(counter)
    }

    fn stock_staff_counter(&mut self, counter: &IndoorObject) {
        let mut r = stream(counter.seed, u64::from_le_bytes(*b"TeaBreak"));
        let main = match r.random_range(0..10) {
            0..=3 => ObjectKind::CoffeeMaker,
            4..=5 => ObjectKind::Kettle,
            6..=7 => ObjectKind::Microwave,
            _ => ObjectKind::DrinkDispenser,
        };
        self.dress_refreshment_counter(counter, refreshments::CounterService::Drinks(Some(main)));
    }
}

#[cfg(test)]
#[test]
fn a_blocked_second_unit_rolls_back_the_whole_run() {
    let mut scene =
        IndoorManifest::generate_with_humans(7_531_961, IndoorLayout::Breakroom, 0.65, 0, 0.)
            .unwrap();
    let mut zone = scene.program.take().unwrap().zones[0].clone();
    scene.envelope = None;
    scene.ceiling_installation = None;
    scene.room_size = Vec3::new(20., 5., 20.);
    scene.objects.clear();
    let counter = &scene.pantry_units(true)[0];
    let start = Transform::from_xyz(-1.5, 0., -1.);
    zone.min = Vec2::splat(-4.);
    zone.max = Vec2::new(start.translation.x + counter.size.x + 0.1, 4.);
    let place = |s: &mut IndoorManifest, row: &[&IndoorObject]| {
        s.install_pantry(&zone, row, start, 0.015, &PlacementStructure::new())
    };
    let mut sink =
        crate::scene::procedural_indoor::objects::audit::fixture(ObjectKind::KitchenSink, 974);
    kitchen::fit_staff_unit(&mut sink, 0.68, true);
    assert_eq!(place(&mut scene, &[counter, &sink]), None);
    assert!(scene.objects.is_empty());
    assert_eq!(place(&mut scene, &[counter]), Some(0));
    assert_eq!(scene.objects[0].kind, ObjectKind::KitchenCounter);
    assert_eq!(scene.objects[0].id, 0);
}
