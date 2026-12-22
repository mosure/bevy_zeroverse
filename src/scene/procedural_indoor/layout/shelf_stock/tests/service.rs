use super::*;
use crate::scene::procedural_indoor::clutter::beverages::{self, cups::CupForm, glassware::Glass};

fn counter_room(activity: IndoorLayout) -> (IndoorManifest, IndoorObject) {
    let mut room = IndoorManifest::generate_with_humans(732, activity, 0.8, 0, 0.).unwrap();
    room.layout = activity;
    room.objects.clear();
    room.envelope = None;
    room.ceiling_installation = None;
    room.rug_supports.clear();
    let program = room.program.as_mut().unwrap();
    program.partitions.clear();
    program.zones.truncate(1);
    program.zones[0].activity = activity;
    program.zones[0].min = Vec2::splat(-3.);
    program.zones[0].max = Vec2::splat(3.);
    program.domain.as_mut().unwrap().clutter = 0.61;
    let mut ledge = audit::fixture(ObjectKind::WallShelf, 0);
    ledge.id = 0;
    ledge.position = Vec3::Y * 1.18;
    ledge.size = Vec3::new(1.35, 0.21, 0.33);
    ledge.yaw = 0.37;
    (room, ledge)
}

#[test]
fn reserve_is_local_and_service_depends_on_nearby_activity() {
    use ObjectKind::*;
    let (mut room, mut shelf) = counter_room(IndoorLayout::Coworking);
    let mut kettle = audit::fixture(Kettle, 7);
    kettle.id = 1;
    let mut offers = [0; 3];
    let mut reservations = 0;
    for seed in 0..384 {
        shelf.seed = seed;
        room.objects = vec![shelf.clone()];
        let booked = room.working_shelf(&shelf);
        reservations += usize::from(booked);
        let program = items::parameters(&room, &shelf);
        for (i, distance) in [0.87, 4.7, 0.87].into_iter().enumerate() {
            kettle.neighbor = i == 2;
            kettle.position = Vec3::Z * distance;
            room.objects.push(kettle.clone());
            assert_eq!(booked, room.working_shelf(&shelf));
            let mut r = stream(seed, 191);
            let purpose = working::pick(&room, &shelf, &program, 1.39, 0.29, &mut r);
            offers[i] += usize::from(matches!(purpose, working::Use::Pantry));
            room.objects.pop();
        }
        room.density = 0.;
        assert!(!room.working_shelf(&shelf));
        room.density = 0.8;
        room.generator_version = working::VERSION - 1;
        assert!(!room.working_shelf(&shelf));
        room.generator_version = working::VERSION;
    }
    assert!((85..235).contains(&reservations), "{reservations}");
    assert_eq!(offers[1], offers[2]);
    assert!(
        offers[0] > offers[1] + 120 && offers[1] > 0 && offers[0] < 340,
        "{offers:?}"
    );
}

#[test]
fn matched_and_mixed_storage_is_dry_and_supported() {
    use ObjectKind::*;
    let (mut room, mut shelf) = counter_room(IndoorLayout::Kitchen);
    let structure = PlacementStructure::from(Vec::new());
    let mut categories = BTreeSet::new();
    let mut pairs = 0;
    let mut mixed = 0;
    let mut singles = 0;
    let mut empty = 0;
    for seed in 0..256 {
        shelf.seed = seed;
        shelf.size.z = 0.19 + (seed % 16) as f32 * 0.011;
        room.objects = vec![shelf.clone()];
        room.furnish_shelf_stock(&structure);
        let run = &room.objects[1..];
        assert!(run.len() <= 4);
        empty += usize::from(run.is_empty());
        singles += usize::from(run.len() == 1);
        for item in run {
            assert_eq!(item.support, Some(0));
            assert_eq!(room.support_plane(item), Some(SupportPlane::Top));
            assert!(room.ornament_clear(item, &shelf), "{seed} {item:?}");
            if !working::tableware(item.kind) {
                continue;
            }
            audit::check(item, &objects::build_manifest_object(&room, item)).unwrap();
            match item.kind {
                Mug => {
                    let profile = beverages::parameters(item);
                    let cup = CupForm::sample(item, &profile);
                    assert!(profile.empty && cup.brew.is_none() && cup.saucer.is_none());
                    categories.insert(0);
                }
                DrinkingGlass => {
                    assert!(Glass::for_object(item).water_depth_fraction.is_none());
                    categories.insert(1);
                }
                Dishware if item.variant == dishware::SPARE_PLATES => {
                    categories.insert(2);
                }
                Dishware if item.variant == dishware::EMPTY_BOWL => {
                    categories.insert(3);
                }
                _ => panic!("unexpected serving {item:?}"),
            }
        }
        for pair in run.windows(2) {
            let [a, b] = pair else { unreachable!() };
            if working::tableware(a.kind) && working::tableware(b.kind) {
                if a.finish_seed == b.finish_seed {
                    assert!(a.finish_seed.is_some());
                    assert_eq!(a.kind, b.kind);
                    assert_eq!(a.size, b.size);
                    assert_eq!(a.variant, b.variant);
                    assert_ne!(a.seed, b.seed);
                    assert_ne!(a.position, b.position);
                    if a.kind == Dishware {
                        let dish = |o| dishware::object_parameters(o, room.generator_version);
                        let (left, right) = (dish(a), dish(b));
                        assert_eq!((left.radius, left.aspect), (right.radius, right.aspect));
                        if left.count == right.count {
                            assert_eq!(left, right);
                        }
                    }
                    pairs += 1;
                } else {
                    mixed += 1;
                }
            }
        }
    }
    assert_eq!(categories.len(), 4);
    assert!(
        pairs > 24 && mixed > 5 && singles > 10 && empty > 6,
        "pairs={pairs} mixed={mixed} singles={singles} empty={empty}"
    );
}

#[test]
fn handle_placement_preserves_stock_and_clears_the_whole_row() {
    let (mut room, mut shelf) = counter_room(IndoorLayout::Kitchen);
    let structure = PlacementStructure::from(Vec::new());
    let (mut mugs, mut turns, mut tidy, mut varied) = (0, 0, 0, 0);
    let version = beverages::cups::PUT_AWAY;
    for seed in 0..1024 {
        shelf.seed = seed;
        shelf.size.z = 0.14 + (seed % 20) as f32 * 0.011;
        shelf.yaw = 0.27 * (seed % 20) as f32;
        let mut stock = |v| {
            room.generator_version = v;
            room.objects = vec![shelf.clone()];
            room.furnish_shelf_stock(&structure);
            room.objects.clone()
        };
        let old = stock(version - 1);
        let new = stock(version);
        assert_eq!(old.len(), new.len());
        let mut previous: Option<&IndoorObject> = None;
        for (before, after) in old.iter().zip(&new).skip(1) {
            assert_eq!(
                (before.kind, before.finish_seed, before.seed),
                (after.kind, after.finish_seed, after.seed)
            );
            assert_eq!(before.position, after.position);
            assert_eq!(before.size, after.size);
            assert!(room.ornament_clear(after, &shelf), "{seed} {after:?}");
            if after.kind != ObjectKind::Mug {
                assert_eq!(before.yaw, after.yaw);
                continue;
            }
            mugs += 1;
            turns += usize::from(after.yaw != before.yaw);
            if let Some(other) = previous.filter(|v| v.finish_seed == after.finish_seed) {
                let dot = (other.yaw - after.yaw).cos();
                tidy += usize::from(dot > 0.998);
                varied += usize::from(dot < 0.85);
                let cup = |m| CupForm::sample(m, &beverages::parameters(m));
                assert_eq!(cup(other).rim_down, cup(after).rim_down);
            }
            previous = Some(after);
        }
    }
    assert!(
        turns > 30 && turns < mugs && tidy > 8 && varied > 8,
        "mugs={mugs} turns={turns} tidy={tidy} varied={varied}"
    );
}
