use super::*;
use crate::scene::procedural_indoor::objects::audit::fixture;
use ObjectKind::*;

#[test]
fn classroom_power_follows_devices_and_preserves_the_projection_site() {
    use crate::scene::procedural_indoor::objects::tables::SHARED_ROW_VARIANT;
    let mut scene =
        IndoorManifest::generate_with_humans(28, IndoorLayout::Classroom, 0.65, 0, 0.).unwrap();
    let program = scene
        .assembly_diagnostics
        .programs
        .iter_mut()
        .find(|p| p.activity == IndoorLayout::Classroom)
        .unwrap();
    let mut desk = fixture(Desk, 4162);
    desk.variant = SHARED_ROW_VARIANT;
    desk.id = 0;
    program.members = vec![0];
    scene.objects = vec![desk.clone()];
    assert!(scene.defer_strip(&desk));
    let idle = scene.service_power_demand(&desk);
    let mut device = fixture(Laptop, 4163);
    device.id = 1;
    device.support = Some(0);
    scene.objects.push(device);
    let portable = scene.service_power_demand(&desk);
    assert!(idle < portable && portable < 1.);
    scene.objects[1].kind = Projector;
    assert!(!scene.defer_strip(&desk));
    assert_eq!(scene.service_power_demand(&desk), 1.);
    scene.objects.pop();
    scene.generator_version = 503;
    assert!(!scene.defer_strip(&desk));
}

#[test]
fn worktop_strips_follow_their_load_and_both_sides_of_a_drink() {
    let mut scene = empty_room();
    for base in [Table, Desk] {
        let mut top = fixture(base, 7487);
        top.id = 0;
        let mut item = fixture(Phone, 5479);
        item.id = 1;
        item.support = Some(0);
        scene.objects = vec![top.clone(), item];
        let phone = scene.service_power_demand(&top);
        scene.objects[1].kind = Monitor;
        let monitor = scene.service_power_demand(&top);
        scene.objects[1].kind = Mug;
        let serving = scene.service_power_demand(&top);
        scene.objects.pop();
        let empty = scene.service_power_demand(&top);
        assert!(serving < empty && empty < phone && phone < monitor);
        for drink in [DrinkingGlass, CoffeeCup, Mug, SodaCan] {
            for (a, b) in [(drink, PowerStrip), (PowerStrip, drink)] {
                assert_eq!(scene.service_prop_gap(base, a, b, 0.012), 0.08);
                assert_eq!(scene.service_prop_gap(base, a, b, 0.10), 0.10);
                let current = scene.generator_version;
                scene.generator_version = 504;
                assert_eq!(scene.service_prop_gap(base, a, b, 0.012), 0.012);
                scene.generator_version = current;
            }
        }
        assert_eq!(scene.service_prop_gap(base, Mug, Phone, 0.012), 0.012);
    }
}

fn empty_room() -> IndoorManifest {
    let mut room =
        IndoorManifest::generate_with_humans(28, IndoorLayout::Conference, 0.7, 0, 0.).unwrap();
    room.objects.clear();
    room.envelope = None;
    room.program = None;
    room.room_size = Vec3::new(9., 4., 9.);
    room.rug_supports.clear();
    room.ceiling_installation = None;
    room
}

#[test]
fn loaded_cart_keeps_the_projector_reservation_and_uses_its_own_devices() {
    let mut scene = empty_room();
    let cart = fixture(MobileCart, 33);
    assert!(scene.defer_strip(&cart));
    assert!(scene.defer_strip(&fixture(Desk, 33)));
    let unused = scene.service_power_demand(&cart);
    let mut child = fixture(Projector, 34);
    child.id = 1;
    child.support = Some(cart.id);
    scene.objects = vec![cart.clone(), child];
    assert!(!scene.defer_strip(&cart));
    scene.objects[1].support = Some(2);
    scene.objects.push(fixture(Cabinet, 45));
    scene.objects[2].id = 2;
    assert_eq!(scene.service_power_demand(&cart), unused);
    scene.objects[1].kind = Mug;
    scene.objects[1].support = Some(0);
    let serving = scene.service_power_demand(&cart);
    assert!(serving > 0. && serving < unused);
    let mut other = scene.objects[1].clone();
    other.id = 3;
    scene.objects.push(other);
    assert_eq!(scene.service_power_demand(&cart), serving);
    scene.objects[3].kind = Phone;
    let charging = scene.service_power_demand(&cart);
    scene.objects[3].kind = CoffeeMaker;
    assert!(unused < charging && charging < scene.service_power_demand(&cart));
    scene.objects[3].kind = PowerStrip;
    assert_eq!(scene.service_power_demand(&cart), 0.);
    scene.generator_version = 499;
    assert!(!scene.defer_strip(&cart));
}

#[test]
fn spare_outlets_remain_possible_and_serving_carts_usually_roll_free() {
    let mut scene = empty_room();
    let mut cart = fixture(MobileCart, 1);
    cart.size = Vec3::new(1.16, 0.88, 0.62);
    cart.yaw = 0.47;
    let mut item = fixture(Mug, 2);
    item.id = 1;
    item.support = Some(0);
    item.size = Vec3::splat(0.13);
    item.position = cart
        .transform()
        .transform_point(Vec3::new(0.32, cart.size.y, 0.));
    let mut n = [0; 3];
    for seed in 0..512 {
        cart.seed = seed;
        for (i, kind) in [Mug, Phone, CoffeeMaker].into_iter().enumerate() {
            item.kind = kind;
            scene.objects = vec![cart.clone(), item.clone()];
            scene.furnish_service_power(&[0]);
            if let Some(strip) = scene.objects.get(2) {
                n[i] += 1;
                assert_eq!(strip.kind, PowerStrip);
                assert_eq!(strip.support, Some(0));
                assert!(scene.prop_clear(strip, &cart, 0.012));
                assert!(scene.prop_clear(&item, &cart, 0.012));
                let old = scene.objects.clone();
                scene.furnish_service_power(&[0]);
                assert_eq!(scene.objects, old);
            }
        }
    }
    assert!(
        n[0] > 0 && n[0] * 3 < n[1] && n[1] < n[2] && n[2] < 512,
        "{n:?}"
    );
}

#[test]
fn leave_a_gap_around_open_cups_in_either_placement_order() {
    let mut scene = empty_room();
    let mut cart = fixture(Cabinet, 15);
    cart.size = Vec3::new(1.34, 0.81, 0.60);
    cart.yaw = 0.61;
    let mut cup = fixture(CoffeeCup, 0);
    cup.id = 1;
    cup.size = Vec3::splat(0.1);
    cup.yaw = cart.yaw;
    cup.support = Some(0);
    cup.position = Vec3::Y * cart.size.y;
    let mut strip = fixture(PowerStrip, 17);
    strip.id = 2;
    strip.size = Vec3::new(0.30, 0.052, 0.096);
    strip.support = Some(0);
    strip.yaw = cart.yaw;
    for (distance, clear) in [(0.23, false), (0.31, true)] {
        strip.position = cart
            .transform()
            .transform_point(Vec3::new(distance, cart.size.y, 0.));
        scene.objects = vec![cart.clone(), cup.clone(), strip.clone()];
        assert_eq!(scene.prop_clear(&cup, &cart, 0.012), clear);
        assert_eq!(scene.prop_clear(&strip, &cart, 0.012), clear);
    }
}

#[test]
fn only_electric_models_raise_power_demand() {
    let mut room = empty_room();
    let cart = fixture(MobileCart, 5);
    for kind in [DrinkDispenser, Kettle] {
        let mut powered = 0;
        for seed in 0..64 {
            let mut device = fixture(kind, seed);
            device.support = Some(0);
            device.id = 1;
            let electric = match kind {
                Kettle => !kettle::parameters(&device).overhead_handle,
                _ => equipment::source_power_port(&device).is_some(),
            };
            room.objects = vec![cart.clone(), device];
            assert_eq!(room.service_power_demand(&cart) == 1., electric);
            powered += usize::from(electric);
        }
        assert!((12..58).contains(&powered), "{kind:?} {powered}");
    }
}

#[test]
fn appliance_leads_use_the_actual_ports_and_replay_only_with_the_right_model() {
    use crate::scene::procedural_indoor::layout::equipment::cable_route_clear;
    let mut room = empty_room();
    let mut station = fixture(Cabinet, 0);
    station.size = Vec3::new(1.68, 0.82, 0.85);
    station.yaw = -0.36;
    let place = |kind, seed, id, x, z| {
        let mut o = fixture(kind, seed);
        o.id = id;
        o.support = Some(0);
        o.solid = false;
        o.position = station
            .transform()
            .transform_point(Vec3::new(x, station.size.y, z));
        o.yaw = station.yaw;
        o
    };
    for kind in [CoffeeMaker, DrinkDispenser, CoffeeGrinder, HotFoodWell] {
        let mut accepted = 0;
        for seed in 0..48 {
            let source = place(kind, seed, 1, -0.25, 0.05);
            let mut strip = place(PowerStrip, seed + 953, 2, 0.29, -0.22);
            strip.size = Vec3::new(0.28, 0.037, 0.075);
            let port = equipment::source_power_port(&source);
            room.objects = vec![station.clone(), source, strip];
            room.connect_equipment();
            let Some(port) = port else {
                assert_eq!(room.objects.len(), 3);
                continue;
            };
            if let Some(lead) = room.objects.get(3) {
                accepted += 1;
                assert_eq!(room.objects.len(), 4);
                assert_eq!(lead.interaction_target, Some(1));
                assert_eq!(lead.cable_target, Some(2));
                let replay = serde_json::from_slice(&serde_json::to_vec(lead).unwrap()).unwrap();
                assert!(cable_route_clear(&room, &replay));
                let cable = lead.cable_path.as_ref().unwrap();
                assert!(lead.transform().transform_point(cable[0]).distance(port) < 1e-5);
                room.objects[1].kind = Vase;
                assert!(!cable_route_clear(&room, &replay));
            }
        }
        assert!(accepted > 0, "{kind:?} had no valid routes");
    }
}
