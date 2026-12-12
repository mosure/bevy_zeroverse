use super::*;
use crate::{
    render::{enable_pbr_material, DisabledPbrMaterial, EnablePbrMaterial},
    scene::procedural_indoor::{geometry::Geometry, humans::HumanSurface},
};
use burn_human_motion::RigDefinition;

fn prepared() -> PreparedActor {
    let parts = [
        HumanSurface::Skin,
        HumanSurface::Top,
        HumanSurface::Trousers,
    ]
    .map(|surface| {
        let mut g = Geometry::default();
        g.cuboid(Vec3::ONE, 0., Transform::IDENTITY);
        let n = g.positions.len();
        let skin = SkinVertices {
            positions: g.positions.iter().copied().map(Vec3::from).collect(),
            normals: g.normals.iter().copied().map(Vec3::from).collect(),
            tangents: Vec::new(),
            indices: vec![[0; 4]; n],
            weights: vec![[1., 0., 0., 0.]; n],
        };
        (surface, (g, skin))
    })
    .into_iter()
    .collect();
    PreparedActor {
        motion_space: None,
        plan: MotionPlan {
            actor_id: 1,
            behavior: "stand".into(),
            support_chair: None,
            prompt_recipe: None,
            request: HumanMotionConfig::default().request("stand".into(), 1, Vec::new()),
        },
        rig: Arc::new(skin::MotionRig {
            parents: vec![None],
            annotation_indices: [0; 21],
            stature: 1.75,
            local_bounds: vec![Some((Vec3::ZERO, Vec3::ONE))],
        }),
        parts,
        frames: vec![MotionFrame {
            bones: vec![Transform::IDENTITY],
            joints: vec![Vec3::ZERO; 21],
            bounds: (Vec3::ZERO, Vec3::ONE),
        }],
        inverse_bind: vec![Mat4::IDENTITY],
        clip: MotionClip {
            schema_version: 1,
            rig: RigDefinition {
                id: "wardrobe".into(),
                joints: vec![],
            },
            fps: 20.,
            provenance: "test".into(),
            identity: None,
            frames: vec![],
        },
    }
}

#[test]
fn installing_a_clip_preserves_active_and_parked_wardrobe_materials() {
    let mut app = App::new();
    app.init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<Assets<SkinnedMeshInverseBindposes>>()
        .add_systems(Update, enable_pbr_material);
    let w = app.world_mut();
    let root = w
        .spawn(IndoorHumanInstance {
            id: 1,
            local_joints: vec![],
            local_head_rotation: Quat::IDENTITY,
        })
        .id();
    let skin_mat = w
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial::default());
    let cloth_mat = w
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial::default());
    let face = w
        .spawn((
            ChildOf(root),
            IndoorHumanSurface(HumanSurface::Skin),
            MeshMaterial3d(skin_mat.clone()),
        ))
        .id();
    let top = w
        .spawn((
            ChildOf(root),
            IndoorHumanSurface(HumanSurface::Top),
            DisabledPbrMaterial {
                material: cloth_mat.clone(),
                ..default()
            },
        ))
        .id();
    assert!(install_actor(w, prepared())
        .unwrap_err()
        .contains("Trousers"));
    assert_eq!(w.get::<Children>(root).unwrap().len(), 2);
    assert!(w.get::<MotionPart>(face).is_none() && w.get::<MotionPart>(top).is_none());
    let pants = w
        .spawn((
            ChildOf(root),
            IndoorHumanSurface(HumanSurface::Trousers),
            DisabledPbrMaterial {
                material: cloth_mat.clone(),
                ..default()
            },
        ))
        .id();
    let accessory = w.spawn(ChildOf(root)).id();
    let mut incomplete = prepared();
    incomplete.parts.remove(&HumanSurface::Top);
    assert!(install_actor(w, incomplete).unwrap_err().contains("Top"));
    assert!(w.get::<MotionPart>(face).is_none());
    let mut complete = prepared();
    // A bind-pose accessory without an authored material on this person is optional.
    complete.parts.insert(
        HumanSurface::Brow,
        prepared().parts.remove(&HumanSurface::Skin).unwrap(),
    );
    install_actor(w, complete).unwrap();
    let previous_joints = w.get::<Actor>(root).unwrap().bones.clone();
    install_actor(w, prepared()).unwrap();
    assert!(previous_joints.iter().all(|&id| w.get_entity(id).is_err()));
    for id in [face, top, pants] {
        assert!(w.get::<MotionPart>(id).is_some());
    }
    assert!(w.get::<ChildOf>(accessory).is_some());
    for id in [top, pants] {
        assert!(w.get::<MeshMaterial3d<StandardMaterial>>(id).is_none());
        assert_eq!(
            w.get::<DisabledPbrMaterial>(id).unwrap().material,
            cloth_mat
        );
        w.entity_mut(id).insert(EnablePbrMaterial);
    }
    app.update();
    for (id, expected) in [(face, &skin_mat), (top, &cloth_mat), (pants, &cloth_mat)] {
        assert_eq!(
            &app.world()
                .get::<MeshMaterial3d<StandardMaterial>>(id)
                .unwrap()
                .0,
            expected
        );
    }
}
