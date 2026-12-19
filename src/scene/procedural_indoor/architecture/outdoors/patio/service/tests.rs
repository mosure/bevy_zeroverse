use super::*;
use crate::scene::procedural_indoor::{
    architecture::outdoors::qualification::check, layout::IndoorLayout,
};

#[test]
fn patio_tableware_respects_the_distribution_bearings_mast_and_rendered_height() {
    let mut room =
        IndoorManifest::generate_with_humans(55, IndoorLayout::Mixed, 0.65, 0, 0.).unwrap();
    let mut kinds = [0; 4];
    let mut places = [0; 3];
    let mut occupied = 0;
    let mut peak = 0;
    let mut sum = 0;
    for seed in 0..1024 {
        let p = Parcel {
            center: Vec2::new(-7., 11.),
            size: Vec2::new(4.8, 4.2),
            kind: 2,
            seed,
            yaw: seed as f32 * 1.29,
        };
        let Some(d) = Dining::fit(&p, OPEN_EDGE_VERSION) else {
            continue;
        };
        room.clutter = default();
        let service = d.service(&p, &room);
        assert_eq!(service.items, d.service(&p, &room).items);
        room.clutter.probability = 0.;
        assert!(d.service(&p, &room).items.is_empty());
        room.clutter.probability = 1.;
        room.clutter.minimum = 1.;
        let busy = d.service(&p, &room);
        assert!(!busy.items.is_empty() && busy.items.len() <= 4);
        room.generator_version = OPEN_EDGE_VERSION - 1;
        assert!(d.service(&p, &room).items.is_empty());
        room.generator_version = OPEN_EDGE_VERSION;
        let height = match &d.furniture {
            Furniture::Picnic { top, .. } => {
                places[0] += 1;
                top.y
            }
            Furniture::Cafe(c) => {
                places[1 + usize::from(c.shade.is_some())] += 1;
                c.height
            }
        };
        if service.items.is_empty() {
            continue;
        }
        occupied += 1;
        for (j, item) in service.items.iter().enumerate() {
            kinds[item.kind as usize] += 1;
            assert!(service.items[..j].iter().all(
                |other| item.center.distance(other.center) > item.radius + other.radius + 0.024
            ));
        }
        let mut a = Assembly::default();
        service.build(&mut a);
        let tris = check(&a);
        peak = peak.max(tris);
        sum += tris;
        let inv = d.transform(&p).compute_affine().inverse();
        let mut feet = [false; 4];
        for point in a.parts.values().flat_map(|g| &g.positions) {
            let v = inv.transform_point3(Vec3::from(*point));
            let (j, obj) = service
                .items
                .iter()
                .enumerate()
                .find(|(_, o)| o.center.distance(v.xz()) <= o.radius + 0.00001)
                .unwrap();
            assert!((height - 0.00001..=height + obj.height + 0.00001).contains(&v.y));
            feet[j] |= (v.y - height).abs() < 0.00001;
            match &d.furniture {
                Furniture::Picnic { top, .. } => {
                    assert!(v.xz().abs().cmplt(0.5 * top.xz() - 0.015).all());
                    assert!(garden::GardenFurniture::stock(seed, *top).bears(
                        *top,
                        obj.center.y - 0.5 * obj.radius,
                        obj.center.y + 0.5 * obj.radius
                    ));
                }
                Furniture::Cafe(c) => {
                    assert!(v.xz().length() < c.radius * 0.98);
                    if let Some(s) = &c.shade {
                        assert!(v.xz().length() > s.mast + 0.023);
                    }
                }
            }
        }
        assert!(feet[..service.items.len()].iter().all(|&f| f));
    }
    let n = places.iter().sum::<usize>();
    eprintln!("terrace tableware: {occupied}/{n} places {places:?} cups/flasks/vases/books {kinds:?}, {sum} triangles, peak {peak}");
    assert!(places.iter().all(|&n| n > 20) && kinds.iter().all(|&n| n > 15));
    assert!((0.67..0.83).contains(&(occupied as f32 / n as f32)));
    assert!(peak <= 500 && sum < 210 * n);
}
