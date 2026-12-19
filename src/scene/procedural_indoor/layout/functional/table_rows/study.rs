use super::*;
use crate::scene::procedural_indoor::{
    items::distribution::ClutterSettings, objects::tables::SHARED_ROW_VARIANT, validation,
};
use std::collections::BTreeMap;

#[derive(Default, Debug)]
struct Study {
    rooms: usize,
    desks: usize,
    seats: usize,
    supplies: usize,
    clear: usize,
    active: usize,
    readers: usize,
    laptops: usize,
    outside: usize,
    occupied: usize,
    equipped: usize,
    equipped_occupied: usize,
    multi: usize,
    unused_active: usize,
    items: BTreeMap<String, usize>,
    tools: [usize; 3],
}

impl Study {
    fn sample(&mut self, seed: u64, policy: ClutterSettings) {
        use ObjectKind::*;
        let room = IndoorManifest::generate_with_clutter(
            seed,
            IndoorLayout::LectureHall,
            0.65,
            0,
            0.75,
            policy,
        )
        .unwrap();
        validation::validate_layout(&room).unwrap();
        room.validate_public_programs().unwrap();
        let start = self.desks;
        for desk in room
            .objects
            .iter()
            .filter(|o| !o.neighbor && o.kind == Desk && o.variant == SHARED_ROW_VARIANT)
        {
            let seats: Vec<_> = room
                .objects
                .iter()
                .filter(|o| o.kind == Chair && o.interaction_target == Some(desk.id))
                .collect();
            let active = room.clutter.sample(desk.seed) > 0.;
            let mut slots = vec![false; seats.len()];
            let prior = self.supplies;
            for item in room.objects.iter().filter(|o| o.support == Some(desk.id)) {
                self.supplies += 1;
                *self.items.entry(format!("{:?}", item.kind)).or_default() += 1;
                if item.kind == Pencil {
                    let front = (item.yaw - desk.yaw).cos();
                    self.tools[0] += 1;
                    self.tools[1] += usize::from(front < 0.);
                    self.tools[2] += usize::from(front.abs() < 42_f32.to_radians().cos());
                }
                assert!(!matches!(
                    item.kind,
                    Printer | DeskFan | Vase | Plant | DocumentTray | DeskOrganizer
                ));
                if matches!(
                    item.kind,
                    Notebook
                        | Notepad
                        | Laptop
                        | Pencil
                        | Phone
                        | WaterBottle
                        | CoffeeCup
                        | Mug
                        | Headphones
                        | SodaCan
                ) {
                    assert!(active, "loose {:?} on clear desk in {seed}", item.kind);
                }
                if !matches!(item.kind, Laptop | Notepad | Notebook) {
                    continue;
                }
                self.readers += 1;
                let owner = &room.objects[item.interaction_target.unwrap()];
                assert_eq!(owner.interaction_target, Some(desk.id));
                assert!(
                    room.chair_item_in_reach(item, owner),
                    "seed {seed}, {:?} on {}",
                    item.kind,
                    desk.id
                );
                if item.kind == Laptop {
                    self.laptops += 1;
                } else {
                    let mut wrong = owner.clone();
                    wrong.position += Vec3::X * 2.;
                    assert!(!room.chair_item_in_reach(item, &wrong));
                    wrong.position = owner.position;
                    wrong.id += 1;
                    assert!(!room.chair_item_in_reach(item, &wrong));
                }
                // Independent proximity proxy, measured after chair insertion
                // and occupant fitting. Include empty, tucked-in chairs too.
                let (which, seat) = seats
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| {
                        let d =
                            |s: &IndoorObject| s.position.xz().distance_squared(item.position.xz());
                        d(a).total_cmp(&d(b))
                    })
                    .unwrap();
                let delta = Quat::from_rotation_y(-seat.yaw) * (item.position - seat.position);
                if delta.x.abs() <= 0.235 && (0.38..=0.895).contains(&-delta.z) {
                    slots[which] = true;
                } else {
                    self.outside += 1;
                }
            }
            let equipped = slots.iter().filter(|&&present| present).count();
            self.multi += usize::from(equipped >= 2);
            self.unused_active += usize::from(active && equipped == 0);
            self.equipped += equipped;
            self.clear += usize::from(prior == self.supplies);
            self.active += usize::from(active);
            self.desks += 1;
            self.seats += seats.len();
            for (s, supplied) in seats.iter().zip(slots) {
                if room.humans.iter().any(|p| p.chair == Some(s.id)) {
                    self.occupied += 1;
                    self.equipped_occupied += usize::from(supplied);
                }
            }
        }
        self.rooms += usize::from(self.desks > start);
    }

    fn assert_varied(&self) {
        assert!(
            self.seats > 100 && self.occupied > 50 && self.desks > self.active && self.clear > 0
        );
        assert!(self.laptops > 5 && self.readers > 2 * self.laptops);
        assert!(self.multi > 0 && self.unused_active > 0);
        assert!(self.outside * 7 < self.readers, "{self:?}");
        assert!(self.equipped_occupied * 4 > self.occupied, "{self:?}");
        assert!(self.equipped * 5 < 4 * self.seats, "{self:?}");
    }
}

#[test]
fn shared_desks_follow_places_and_keep_clutter_control() {
    let mut regular = Study::default();
    for seed in 0..32 {
        regular.sample(seed, ClutterSettings::default());
    }
    regular.assert_varied();

    let mut off = Study::default();
    let mut light = Study::default();
    let mut busy = Study::default();
    for seed in 0..12 {
        for (study, probability, amount) in [
            (&mut off, 0., 1.),
            (&mut light, 1., 0.05),
            (&mut busy, 1., 1.),
        ] {
            study.sample(
                seed,
                ClutterSettings {
                    probability,
                    minimum: amount,
                    maximum: amount,
                    ..Default::default()
                },
            );
        }
    }
    assert!(off.seats > 0 && off.active == 0 && off.readers == 0);
    assert_eq!(off.seats, light.seats);
    assert_eq!(off.seats, busy.seats);
    assert!(busy.readers > light.readers && busy.supplies > light.supplies);
}

#[test]
#[ignore = "measure seeded shared desks with occupied and unoccupied places"]
fn shared_desk_census() {
    let mut study = Study::default();
    for seed in 0..192 {
        study.sample(seed, ClutterSettings::default());
    }
    println!("Shared desks {study:?}");
    study.assert_varied();
    let [total, flipped, across] = study.tools;
    assert!(total > 100 && flipped * 5 > total && flipped * 5 < total * 4 && across > 5);
}
