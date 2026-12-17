use super::*;
use crate::scene::procedural_indoor::{
    objects::{audit, build_manifest_object, presentation::artwork::stand},
    validation::validate_layout,
};
use std::collections::BTreeSet;

fn room(seed: u64, n: usize) -> IndoorManifest {
    IndoorManifest::generate_with_humans(seed, IndoorLayout::Mixed, 0.65, n, 0.45).unwrap()
}

#[test]
fn long_corridors_keep_both_quiet_walls_and_large_installations() {
    let mut rooms = [0; 2];
    let mut installed = [0.; 2];
    let mut bare = [0; 2];
    let mut large = [0; 2];
    for seed in 6_209_000..6_209_384 {
        let scene =
            IndoorManifest::generate_with_humans(seed, IndoorLayout::Hallway, 0.65, 0, 0.45)
                .unwrap();
        let group = usize::from(scene.art_interest() >= 0.25);
        let area = scene
            .objects
            .iter()
            .filter(|o| !o.neighbor && o.kind == ObjectKind::WallArt && o.support.is_none())
            .map(|o| o.size.x * o.size.y)
            .sum::<f32>();
        rooms[group] += 1;
        installed[group] += area;
        bare[group] += usize::from(area == 0.);
        large[group] += usize::from(area > 3.);
    }
    eprintln!("corridors {rooms:?}, no hanging {bare:?}, large {large:?}, area {installed:?}");
    assert!(bare[0] >= 4 && bare[1] > 0);
    assert!(large[0] >= 5 && large[1] > 60);
    assert!(installed[0] / (rooms[0] as f32) < installed[1] / (rooms[1] as f32));
}

#[test]
fn a_low_demand_for_pictures_does_not_rule_out_a_planted_divider() {
    let scene = room(317218, 0);
    assert!(scene.commission_fraction() < 1.);
    let divider = scene
        .objects
        .iter()
        .find(|o| garden::stock(o).is_some() && scene.partition_art_backed(o))
        .expect("planted divider");
    assert!(!divider.solid && divider.support.is_none());
    validate_layout(&scene).unwrap();
}

#[test]
fn artwork_on_a_shelf_clears_adjacent_wall_speakers() {
    use crate::scene::procedural_indoor::layout::equipment::services;
    for seed in [1653085, 1658695] {
        let s = room(seed, 0);
        let speaker = s
            .objects
            .iter()
            .find(|o| o.kind == ObjectKind::Speaker && services::is_wall_service(o))
            .unwrap();
        assert!(services::mounted_clear(&s, speaker), "{seed}");
        validate_layout(&s).unwrap();
    }
}

#[test]
fn wall_commissions_follow_use_and_clearance_and_replay_independently_of_rig_size() {
    let mut living = BTreeSet::new();
    let mut folded = BTreeSet::new();
    let mut turned = BTreeSet::new();
    let mut quiet = 0;
    let mut large = 0;
    let mut dispersed = 0;
    let mut visits = 0;
    let mut teams = BTreeSet::new();
    for seed in 317160..317480 {
        let s = room(seed, 0);
        if s.layout == IndoorLayout::Courtyard {
            continue;
        }
        let mut work = false;
        let mut normals = Vec::new();
        for o in s.objects.iter().filter(|o| !o.neighbor) {
            if o.kind == ObjectKind::WallArt && o.support.is_none() {
                let normal = o.transform().rotation * Vec3::Z;
                if normals.iter().all(|v| normal.dot(*v) < 0.98) {
                    normals.push(normal);
                }
                if o.size.x * o.size.y > 3. {
                    assert!(s.wall_attachment_clear(o), "{seed}: {o:?}");
                    large += 1;
                }
            }
            let garden = garden::stock(o);
            if garden.is_none() && !relief::applies(o) {
                continue;
            }
            let venues = if let Some(stock) = garden {
                teams.insert(garden::Style::choose(o.seed, stock));
                &mut living
            } else if o.variant == relief::ROUNDELS {
                &mut turned
            } else {
                &mut folded
            };
            venues.insert(format!("{:?}", s.layout));
            assert!(!o.solid && o.support.is_none());
            let (lo, hi) = o.bounds();
            assert!(s.wall_attachment_clear(o), "{seed}: {o:?}");
            assert!(!s.entry_approach_overlaps(lo, hi));
            assert!(!s
                .functional_programs()
                .iter()
                .flat_map(|p| &p.reservations)
                .any(|v| v.overlaps(lo, hi)));
            work = true;
        }
        dispersed += usize::from(normals.len() > 1);
        if work {
            validate_layout(&s).unwrap();
            if visits < 5 {
                assert_eq!(s.objects, room(seed, 2).objects, "rig altered room {seed}");
            }
            visits += 1;
        } else if !s
            .objects
            .iter()
            .any(|o| o.kind == ObjectKind::WallArt && !o.neighbor)
        {
            quiet += 1;
        }
    }
    eprintln!(
        "indoor commissions {visits}, quieter {quiet}, venues {}/{}/{}, planting systems {}",
        living.len(),
        folded.len(),
        turned.len(),
        teams.len()
    );
    assert!(visits > 28 && visits < 205 && quiet > 9);
    assert!(living.len() >= 10 && folded.len() >= 3 && turned.len() >= 3);
    assert!(teams.len() >= 4);
    eprintln!("{large} large works, {dispersed} rooms with works on distinct elevations");
    assert!(large > 20 && dispersed > 50);
}

#[test]
fn a_large_work_uses_a_free_wall_and_respects_oblique_wall_coordinates() {
    let mut s = room(317197, 0);
    s.objects.clear();
    let tf = Transform::from_xyz(2.4, 0., -4.2).with_rotation(Quat::from_rotation_y(-1.18));
    let mut o = audit::fixture(ObjectKind::WallArt, 0);
    o.position = tf.transform_point(Vec3::new(-1.2, 1.25, 0.042));
    o.yaw = -1.18;
    s.objects.push(o);
    assert!(s.has_composition((tf, 6.), None));
    assert!(!s.has_composition((tf, 6.), Some(s.objects[0].id)));
    assert!(!s.has_composition((tf, 2.), None));
    s.objects[0].position += tf.rotation * Vec3::Z;
    assert!(!s.has_composition((tf, 6.), None));
}

#[test]
fn tall_editions_can_fit_a_narrow_pier_without_clipping_the_return() {
    let mut piers = 0;
    let mut enlarged = 0;
    let mut original = 0;
    let mut widths = BTreeSet::new();
    for seed in 317160..317176 {
        let mut s = room(seed, 0);
        s.objects.clear();
        for (tf, width) in wall_runs::installation_walls(&s) {
            if !(1.1..2.5).contains(&width) {
                continue;
            }
            let x = width * 0.12;
            let mut o = audit::fixture(ObjectKind::WallArt, 12);
            o.id = 0;
            o.size = Vec3::new(0.29, 0.48, 0.04);
            o.position = tf.transform_point(Vec3::new(x, 1.26, 0.021));
            o.yaw = tf.rotation.to_euler(EulerRot::YXZ).0;
            if !s.installation_clear(&[], tf, x, &o) {
                continue;
            }
            piers += 1;
            for i in 0..16 {
                o.seed = i;
                s.objects.push(o.clone());
                s.fit_larger_editions(&[], 0.5);
                let picture = s.objects.pop().unwrap();
                if o == picture {
                    original += 1;
                    continue;
                }
                enlarged += 1;
                assert!(picture.size.y > o.size.y);
                assert!(x + picture.size.x * 0.5 < width * 0.5 - 0.08);
                assert!(s.installation_clear(&[], tf, x, &picture));
                widths.insert((picture.size.x * 100.).round() as usize);
            }
            if piers > 5 {
                break;
            }
        }
        if piers > 5 {
            break;
        }
    }
    assert!(
        enlarged > 8 && original > 8 && widths.len() > 5,
        "{piers} piers, {original} small, {enlarged} tall, {widths:?}"
    );
}

#[test]
fn larger_editions_keep_their_centre_and_yield_to_neighbors_and_structure() {
    let mut s = room(317160, 0);
    s.objects.clear();
    let mut o = audit::fixture(ObjectKind::WallArt, 12);
    o.size = Vec3::new(0.325, 0.26, 0.04);
    o.id = 0;
    let (tf, width) = wall_runs::installation_walls(&s)
        .into_iter()
        .find(|(tf, w)| {
            if *w < 4. {
                return false;
            }
            let mut envelope = o.clone();
            envelope.position = tf.transform_point(Vec3::new(0., 0.86, 0.021));
            envelope.size = Vec3::new(1.6, 1.28, 0.04);
            envelope.yaw = tf.rotation.to_euler(EulerRot::YXZ).0;
            s.installation_clear(&[], *tf, 0., &envelope)
        })
        .unwrap();
    o.position = tf.transform_point(Vec3::new(0., 1.37, 0.021));
    o.yaw = tf.rotation.to_euler(EulerRot::YXZ).0;
    let mut bigger = 0;
    s.objects.push(o.clone());
    for seed in 0..64 {
        o.seed = seed;
        s.objects[0] = o.clone();
        s.fit_larger_editions(&[], 0.7);
        let revised = s.objects[0].clone();
        if revised.size == o.size {
            continue;
        }
        bigger += 1;
        assert!(s.perimeter_attachment_face(&revised).is_some());
        assert_eq!(o.position.xz(), revised.position.xz());
        assert_eq!(o.size.z, revised.size.z);
        assert!((o.size.x / o.size.y - revised.size.x / revised.size.y).abs() < 1e-5);
        assert!((revised.position.y + 0.5 * revised.size.y - 1.5).abs() < 1e-5);
        s.objects[0] = o.clone();
        let block = o.position + Vec3::Y * (o.size.y + 0.09);
        s.fit_larger_editions(&[(block, block + Vec3::splat(0.04))], 0.7);
        assert_eq!(s.objects[0], o);

        let mut other = o.clone();
        other.id = 1;
        other.position += tf.rotation * Vec3::X * (0.42 * width);
        s.objects.push(other);
        s.fit_larger_editions(&[], 0.7);
        assert_eq!(s.objects[0], o);
        s.objects.pop();
    }
    assert!(bigger > 10 && bigger < 62);
}

#[test]
fn art_demand_depends_on_exhibits_and_meeting_areas_instead_of_venue_name() {
    use wall_composition::WallComposition;
    let mut s = room(317169, 0);
    s.objects.clear();
    let empty = WallComposition::sample(&s);
    let count = s.wall_decoration_count(ObjectKind::WallArt);
    for &layout in &IndoorLayout::PROFILES {
        s.layout = layout;
        assert_eq!(empty, WallComposition::sample(&s));
        assert_eq!(count, s.wall_decoration_count(ObjectKind::WallArt));
    }
    s.objects.push(audit::fixture(ObjectKind::ArtistEasel, 12));
    let salon = WallComposition::sample(&s);
    assert!(salon.weights[0] > empty.weights[0]);
    s.objects.push(audit::fixture(ObjectKind::Lectern, 99));
    let shared = WallComposition::sample(&s);
    assert!(shared.weights[1] > salon.weights[1]);
}

#[test]
fn accessory_art_stays_on_real_supports_and_respects_table_selection() {
    let mut hosts = BTreeSet::new();
    let mut venues = BTreeSet::new();
    let mut pictures = 0;
    let mut sculpture = 0;
    let mut low = 0;
    let mut tall = 0;
    for seed in 317160..317416 {
        let s = room(seed, 0);
        if s.layout == IndoorLayout::Courtyard {
            continue;
        }
        for o in &s.objects {
            let Some(id) = o.support else { continue };
            let parent = &s.objects[id];
            if parent.kind == ObjectKind::ExhibitPlinth || o.neighbor {
                continue;
            }
            if stand::applies(o) {
                assert_eq!(wall::mount_offset(o), None);
                pictures += 1;
            } else if o.kind == ObjectKind::Sculpture {
                sculpture += 1;
                low += usize::from(o.size.y < 0.8 * o.size.x);
                tall += usize::from(o.size.y > 1.5 * o.size.x);
            } else {
                continue;
            }
            hosts.insert(format!("{:?}", parent.kind));
            venues.insert(format!("{:?}", s.layout));
            assert!(s.permits_table_item(parent, o.kind));
            assert!(s.support_plane(o).is_some());
            assert!(s.prop_clear(o, parent, 0.));
            assert!(o.position.y + o.size.y < s.room_size.y);
            let a = build_manifest_object(&s, o);
            let stats = audit::check(o, &a).unwrap();
            assert!(stats.min_y_m.abs() < 0.001);
        }
    }
    eprintln!(
        "personal pieces {pictures} prints {sculpture} sculpture on {} supports across {} venues",
        hosts.len(),
        venues.len()
    );
    assert!(pictures >= 12 && sculpture >= 3 && hosts.len() >= 4 && venues.len() >= 7);
    assert!(low > 0 && tall > 0, "low {low}, tall {tall}");
}

#[test]
fn clutter_opt_out_prevents_both_small_pictures_and_sculptures_on_tables() {
    let mut s = room(317197, 0);
    s.objects.clear();
    let mut support = audit::fixture(ObjectKind::SideTable, 101);
    support.id = 0;
    support.size = Vec3::new(0.7, 0.6, 0.64);
    s.objects.push(support);
    for seed in 0..512 {
        s.objects[0].seed = seed;
        s.seed = seed;
        s.clutter.probability = 0.;
        s.furnish_small_works(&[]);
        assert_eq!(s.objects.len(), 1);
    }
}
