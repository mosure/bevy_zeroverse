//! Reserve access to a computer while placing loose desk equipment. This is
//! a furnishing preference, before seating, never a replay validity rule.
use super::*;
use crate::scene::procedural_indoor::footprint::Footprint;

pub(in super::super) fn operator_clear(
    scene: &IndoorManifest,
    desk: &IndoorObject,
    prop: &IndoorObject,
) -> bool {
    if desk.kind != ObjectKind::Desk
        || prop.size.y < 0.145
        || matches!(prop.kind, ObjectKind::Laptop | ObjectKind::Monitor)
        || scene.generator_version < 517
    {
        return true;
    }
    let footprint = Footprint::object(prop);
    for screen in scene.objects.iter().filter(|o| {
        o.support == Some(desk.id) && matches!(o.kind, ObjectKind::Laptop | ObjectKind::Monitor)
    }) {
        let Some(seat) = screen
            .interaction_target
            .and_then(|id| scene.objects.get(id))
            .filter(|o| o.kind == ObjectKind::Chair && o.interaction_target == Some(desk.id))
        else {
            continue;
        };
        if obstructs(footprint, prop.size.y, seat.position.xz(), screen) {
            return false;
        }
    }
    true
}

fn obstructs(prop: Footprint, height: f32, seat: Vec2, screen: &IndoorObject) -> bool {
    // A fan at the front edge may sit below eye level and still block
    // both hands. Keep a hand-width to each side of the seat-to-device
    // line, including angled laptops and either side of a shared bench.
    let delta = seat - screen.position.xz();
    let lane = Footprint::oriented(
        screen.position.xz() + delta * 0.5,
        Vec2::new(0.23, delta.length()),
        delta.x.atan2(delta.y),
    );
    if prop.overlaps(lane, 0.) {
        return true;
    }
    // Only taller objects need to clear the viewer's wider line of
    // sight. A low speaker or mug can still sit next to the keyboard.
    height > 0.25 && prop.obstructs_view(seat, Footprint::object(screen))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::objects::audit::fixture;

    #[test]
    fn a_fan_beside_the_operator_does_not_need_a_bare_desk() {
        for angle in [0., 0.58, -1.83, std::f32::consts::PI] {
            let mut screen = fixture(ObjectKind::Monitor, 11);
            screen.size = Vec3::new(0.78, 0.51, 0.22);
            screen.yaw = angle;
            let at = |x, z| screen.transform().transform_point(Vec3::new(x, 0., z)).xz();
            let seat = at(0., 0.92);
            let prop = |x, z| Footprint::oriented(at(x, z), Vec2::splat(0.13), angle + 0.29);
            assert!(obstructs(prop(0.09, 0.49), 0.19, seat, &screen));
            assert!(!obstructs(prop(-0.32, 0.24), 0.19, seat, &screen));
            assert!(obstructs(prop(-0.32, 0.24), 0.38, seat, &screen));
            assert!(!obstructs(prop(0.42, 0.46), 0.38, seat, &screen));
            assert!(!obstructs(prop(0., -0.32), 0.38, seat, &screen));
        }
    }
}
