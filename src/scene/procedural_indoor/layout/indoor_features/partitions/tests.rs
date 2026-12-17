use super::*;
use crate::scene::procedural_indoor::validation::validate_layout;
use std::collections::BTreeSet;

#[test]
fn real_piers_accept_both_faces_but_exclude_glass_reveals_and_unsupported_work() {
    let mut profiles = BTreeSet::new();
    let mut directions = BTreeSet::new();
    let mut planted = 0;
    let mut pictures = 0;
    let mut signed = 0;
    for seed in 330120..330328 {
        let profile = if seed % 4 == 0 {
            IndoorLayout::Hallway
        } else {
            IndoorLayout::Mixed
        };
        let build = |n| IndoorManifest::generate_with_humans(seed, profile, 0.67, n, 0.45).unwrap();
        let s = build(0);
        let Some(p) = &s.program else {
            continue;
        };
        let mut occupied = false;
        for o in s.objects.iter().filter(|o| s.partition_art_backed(o)) {
            assert!(!o.solid && o.support.is_none());
            assert!(s.wall_attachment_clear(o));
            assert!(s.perimeter_attachment_face(o).is_none());
            let mut sources = 0;
            visit(&s, |pier| {
                if !pier.supports(&s, o) {
                    return;
                }
                sources += 1;
                let n = pier.face.rotation * Vec3::Z;
                let mut shifted = o.clone();
                shifted.position += n * 0.03;
                assert!(!s.partition_art_backed(&shifted));
                shifted.position = o.position;
                shifted.yaw += std::f32::consts::PI;
                assert!(!s.partition_art_backed(&shifted));
                shifted.yaw = o.yaw;
                shifted.position.y = pier.low - 0.02;
                assert!(!pier.supports(&s, &shifted));
                shifted.position = o.position;
                shifted.size.x = pier.width + 0.04;
                assert!(!pier.supports(&s, &shifted));
                directions.insert((n.x.round() as i32, n.z.round() as i32));
                let (a, b) = o.bounds();
                for (lo, hi) in s.camera_obstacles() {
                    if (lo, hi) != pier.backing {
                        assert!(!(lo.cmplt(b).all() && hi.cmpgt(a).all()), "{seed} {o:?}");
                    }
                }
            });
            assert_eq!(sources, 1);
            occupied = true;
            if garden::stock(o).is_some() {
                planted += 1;
            } else {
                pictures += 1;
            }
        }
        if occupied {
            validate_layout(&s).unwrap();
            signed += usize::from(!p.room_signs.is_empty());
            if profiles.len() < 4 {
                assert_eq!(s.objects, build(2).objects);
            }
            profiles.insert(format!("{:?}", s.layout));
        }
    }
    eprintln!("partition works {pictures} pictures, {planted} living, {signed} with signage, {} profiles, {} directions",profiles.len(),directions.len());
    assert!(pictures >= 15 && planted >= 1 && signed >= 3 && profiles.len() >= 4);
    assert_eq!(directions.len(), 4);
}
