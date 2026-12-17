//! Eye-level RGB, labels and calibrated depths at a single outlook and a long gallery.
use super::*;

#[test]
#[ignore = "furnished exterior sightlines on software or hardware Vulkan"]
fn courtyard_lookouts_at_seated_and_standing_heights() {
    let _guard = SAMPLER.lock().unwrap();
    let mut used = None;
    for (long, arched) in [(false, false), (true, false), (false, true)] {
        let (seed, edge) = (0..128)
            .filter(|s| Some(*s) != used)
            .find_map(|seed| {
                let room = IndoorManifest::generate_with_humans(
                    seed,
                    IndoorLayout::Courtyard,
                    0.65,
                    0,
                    0.,
                )
                .unwrap();
                let edge = room
                    .envelope
                    .as_ref()?
                    .walls
                    .iter()
                    .find(|w| {
                        w.open_frontage.as_ref().is_some_and(|f| {
                            if arched {
                                f.arch_rise_m.is_some_and(|r| r > 0.72) && f.bays_m.len() >= 2
                            } else if long {
                                f.bays_m.len() >= 4
                            } else {
                                f.bays_m.len() == 1
                            }
                        })
                    })?
                    .edge;
                Some((seed, edge))
            })
            .unwrap();
        used = Some(seed);
        let cfg = camera_config(seed, IndoorLayout::Courtyard);
        let modes = cfg.render_modes.clone();
        let (mut app, room) = load(cfg);
        let e = room.envelope.as_ref().unwrap();
        let tf = e.wall_transform(edge);
        let f = e.open_frontage(edge).unwrap();
        let bays = &f.bays_m;
        let middle = (bays.first().unwrap().x + bays.last().unwrap().y) * 0.5;
        let shots = [(1.25, -1.), (1.70, 1.)].map(|(height, side)| {
            let target = tf.transform_point(Vec3::new(middle, 1.55, -0.8));
            let eye = [3.6, 2.7, 4.8, 2.1]
                .into_iter()
                .find_map(|depth| {
                    [1.65, 0.8, -0.6, 0.]
                        .into_iter()
                        .map(|offset| {
                            tf.transform_point(Vec3::new(middle + side * offset, height, depth))
                        })
                        .find(|&eye| room.camera_clear(eye) && room.camera_view_clear(eye, target))
                })
                .expect("unobstructed eye position inside the court");
            (eye, target)
        });
        aim(&mut app, &shots, 68.);
        let sample = capture(&mut app, vec![], modes);
        assert_eq!(sample.views.len(), shots.len());
        let mut arches = 0;
        for (i, view) in sample.views.iter().enumerate() {
            let (beyond, parapet, faces) = inspect_bay_depths(&room, view);
            eprintln!("outlook seed {seed}, {} bays, view {i}: {beyond} samples outside, {parapet} parapet, {faces} on arches", bays.len());
            arches += faces;
            assert!(beyond >= 48 && parapet >= 20);
        }
        if arched {
            assert!(
                arches >= 16,
                "expected measurable depth and wall labels above arch at {seed}"
            );
        }
        if let Some(dir) = std::env::var_os("ZEROVERSE_PATIO_VIEWS") {
            let dir = std::path::PathBuf::from(dir);
            std::fs::create_dir_all(&dir).unwrap();
            save_color_gallery_to(&sample, 2, &[0], &dir.join(format!("outlook-{seed}.png")));
        }
    }
}
