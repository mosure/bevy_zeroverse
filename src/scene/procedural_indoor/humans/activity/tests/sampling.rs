use super::*;

#[test]
#[ignore = "bounded populated-room motion admission sample"]
fn supported_activity_room_sample() {
    use std::time::Instant;
    for layout in [
        IndoorLayout::Coworking,
        IndoorLayout::Conference,
        IndoorLayout::FitnessRoom,
        IndoorLayout::CyclingStudio,
        IndoorLayout::YogaStudio,
    ] {
        let mut offered = [0; 4];
        let mut admitted = [0; 4];
        let mut carried = 0;
        let mut revolutions = 0;
        let time = Instant::now();
        for seed in 93000..93006 {
            let mut scene =
                IndoorManifest::generate_with_humans(seed, layout, 0.65, 1, 1.).unwrap();
            scene.indoor_motion = Some(IndoorMotionReport::new(IndoorMotionConfig {
                supported_person_fraction: 1.,
                chair_fraction: 1.,
                ..default()
            }));
            select(&mut scene, &[], None);
            let class = |a: &SupportedActivity| match a.action {
                SupportedAction::Seated { .. } => 0,
                SupportedAction::Pedal { .. } => 1,
                SupportedAction::BeltWalk => 2,
                SupportedAction::Stretch => 3,
            };
            for a in &scene.supported_activities {
                offered[class(a)] += 1;
            }
            let (mut g, _) = bevy::tasks::block_on(SceneGeometry::build(&scene));
            motion::prepare(&mut scene, &mut g);
            for a in &scene.supported_activities {
                admitted[class(a)] += 1;
                revolutions += usize::from(matches!(
                    a.action,
                    SupportedAction::Pedal { rocking_angle: 0. }
                ));
                if matches!(a.action, SupportedAction::BeltWalk) {
                    eprintln!("belt fixture {seed} {}", a.actor_id);
                }
            }
            for m in &scene.indoor_motion.as_ref().unwrap().mechanisms {
                if let Some(id) = m.rider_id {
                    carried += 1;
                    let clip = scene
                        .supported_activities
                        .iter()
                        .find(|a| a.actor_id == id)
                        .expect("rider clip");
                    eprintln!(
                        "chair fixture {layout:?} {seed} {id}, {:.3} m / {:.1} degrees, {:?}",
                        m.translation_m.length(),
                        m.angle_radians.to_degrees(),
                        clip.action
                    );
                }
            }
        }
        assert!(admitted.iter().zip(offered).all(|(&a, o)| a <= o));
        match layout {
            IndoorLayout::CyclingStudio => assert!(revolutions > 0 && admitted[1] > revolutions),
            IndoorLayout::YogaStudio => assert!(admitted[3] > 0),
            IndoorLayout::FitnessRoom => assert!(admitted[2] > 0),
            IndoorLayout::Coworking => assert!(carried > 0),
            _ => {}
        }
        eprintln!("{layout:?} 6 populated rooms offered {offered:?} admitted {admitted:?} carried {carried} full pedals {revolutions}, {:.3}s",time.elapsed().as_secs_f32());
    }
}
