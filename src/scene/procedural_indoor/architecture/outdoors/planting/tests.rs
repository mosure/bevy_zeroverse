use super::*;
use std::collections::BTreeSet;

#[test]
fn rotated_root_groups_preserve_parcel_clearance_and_span_two_dimensions() {
    let mut species = BTreeSet::new();
    let mut groups = 0;
    let mut open = 0;
    let mut rows = 0;
    for seed in 0..512 {
        let p = Parcel {
            center: Vec2::new(-11.2, 8.4),
            yaw: seed as f32 * 0.089,
            size: Vec2::new(
                2.3 + (seed % 17) as f32 * 0.27,
                2.74 + (seed % 23) as f32 * 0.23,
            ),
            kind: 1 + (seed % 2) as u8,
            seed,
        };
        let plants = sample(seed / 2, &p);
        assert_eq!(plants, sample(seed / 2, &p));
        assert_eq!(
            plants.len(),
            stream(seed, 2).random_range(1_i32..=4) as usize
        );
        let inv = Quat::from_rotation_y(-p.yaw);
        for (i, plant) in plants.iter().enumerate() {
            species.insert(plant.variant);
            assert!(plant.size.min_element() > 0. && plant.size.y <= 4.501);
            assert!(plant.cable_path.is_none() && plant.support.is_none());
            let at = inv * (plant.position - Vec3::new(p.center.x, ground::PATIO, p.center.y));
            let rotation = Quat::from_rotation_y(plant.yaw - p.yaw);
            for x in [-0.5, 0.5] {
                for z in [-0.5, 0.5] {
                    let corner =
                        (at + rotation * Vec3::new(x * plant.size.x, 0., z * plant.size.z)).xz();
                    assert!((p.size * 0.5 - corner.abs()).min_element() > 0.055);
                }
            }
            for other in plants.iter().skip(i + 1) {
                let d = (other.position - plant.position).xz().normalize();
                let support = |o: &IndoorObject| {
                    let q = Quat::from_rotation_y(o.yaw);
                    (d.dot((q * Vec3::X).xz()).abs() * o.size.x
                        + d.dot((q * Vec3::Z).xz()).abs() * o.size.z)
                        * 0.5
                };
                let distance = plant.position.distance(other.position);
                assert!(support(plant) + support(other) <= 0.941 * distance + 1e-5);
            }
        }
        let mut values = Vec::new();
        measure(&p, &plants, None, &mut values);
        if let Some((_, fraction)) = values
            .iter()
            .find(|(k, _)| *k == "exterior_root_triangle_area_fraction")
        {
            groups += 1;
            open += usize::from(*fraction > 0.055);
            rows += usize::from(*fraction < 0.018);
        }
    }
    assert!(species.len() >= 13, "{species:?}");
    assert!(
        groups > 210 && open > 50 && rows > 45,
        "{groups}, {open}, {rows}"
    );
}
