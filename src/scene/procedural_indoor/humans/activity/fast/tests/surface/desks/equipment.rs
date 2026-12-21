use super::*;
use crate::scene::procedural_indoor::{humans::poses::contact_tests::contact_above, objects};

/// These four people could be excluded by a padded box corner even
/// though their legs fit under the table. Test actual skinned surfaces
/// against the desk contents while both actors and furniture can move.
#[test]
fn seated_gestures_clear_the_equipment_above_the_knees() {
    use IndoorLayout::{LectureHall, Mixed, OpenOffice};
    for (seed, layout, attendance, wearer) in [
        (5_908_123, Mixed, 0.45, 2_462_588_726_511_252_399),
        (5_024_464, OpenOffice, 0.45, 6_502_712_614_560_027_940),
        (9_287_154, Mixed, 1., 9_004_901_594_200_634_644),
        (9_288_276, LectureHall, 1., 5_808_469_149_062_087_520),
    ] {
        let mut scene =
            IndoorManifest::generate_with_humans(seed, layout, 0.65, 0, attendance).unwrap();
        let geometry = prepare_seated_motion(&mut scene, true);
        let index = scene.wearer_index(wearer);
        let h = &scene.humans[index];
        let chair = h.chair.unwrap();
        let desk = &scene.objects[scene.objects[chair].interaction_target.unwrap()];
        assert_eq!(desk.kind, ObjectKind::Desk);
        let body = &geometry.humans[index];
        let clip = body.fast_clip.as_ref().unwrap();
        let plan = scene
            .supported_activities
            .iter()
            .find(|p| p.actor_id == h.id)
            .unwrap();
        let first = clip.at(plan.phase(0.));
        let mut travel = 0_f32;
        for step in 0..=8 {
            let t = step as f32 / 8.;
            let carrier = |id| {
                scene
                    .indoor_motion
                    .as_ref()
                    .and_then(|r| r.mechanism_for_object(id))
                    .and_then(|m| m.rigid_transform_at(t))
                    .unwrap_or_default()
                    .compute_affine()
            };
            let local = (carrier(chair) * h.transform().compute_affine()).inverse();
            let frame = clip.at(plan.phase(t));
            for joint in [7, 11] {
                travel = travel.max(frame.joints[joint].distance(first.joints[joint]));
            }

            // Batch the rigid props so the oracle skins the person once per pose.
            let mut mesh = objects::Assembly::default();
            for prop in scene
                .objects
                .iter()
                .filter(|p| p.support == Some(desk.id) && p.kind != ObjectKind::Cable)
            {
                let tf = local * carrier(prop.id) * prop.transform().compute_affine();
                for (key, g) in &geometry.objects[prop.id].parts {
                    let part = mesh.parts.entry(key.clone()).or_default();
                    let base = part.positions.len() as u32;
                    part.indices.extend(g.indices.iter().map(|i| base + i));
                    part.positions.extend(
                        g.positions
                            .iter()
                            .map(|&p| tf.transform_point3(Vec3::from_array(p)).to_array()),
                    );
                }
            }
            assert!(!mesh.parts.is_empty());
            let surface =
                (local * carrier(desk.id)).transform_point3(desk.position + Vec3::Y * desk.size.y);
            assert!(
                !contact_above::<false>(surface.y - 0.01, &mesh, body, Some(&frame)),
                "room {seed} at {t}"
            );
        }
        assert!(travel > 0.01, "room {seed} wrist travel {travel}");
    }
}
