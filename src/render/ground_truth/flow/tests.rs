use super::*;

fn geometry() -> ExtractedGeometry {
    ExtractedGeometry {
        generation: 1,
        vertices: vec![
            Vertex {
                position: [1., 2., 3.],
                normal: [0., 1., 0.],
                instance: 0
            };
            3
        ],
        instances: vec![Instance {
            world_from_local: Mat4::IDENTITY.to_cols_array_2d(),
            normal_from_local: Mat4::IDENTITY.to_cols_array_2d(),
            semantic: 1,
            padding: [0; 3],
        }],
        indices: vec![0, 1, 2],
        topology: vec![ObjectTopology {
            entity: Entity::PLACEHOLDER,
            mesh: Handle::<Mesh>::default().id(),
            vertices: 0..3,
            indices_hash: 7,
        }],
        ..default()
    }
}

#[test]
fn stationary_flow_requires_exact_generation_and_transforms() {
    let mut geometry = geometry();
    let snapshot = Snapshot::new(&geometry);
    assert!(snapshot.matches(&geometry));
    geometry.generation += 1;
    assert!(
        !snapshot.matches(&geometry),
        "an unqualified mesh change cannot reuse flow"
    );
    geometry.deformation = Some(deformation::VertexUpdate {
        base_generation: 1,
        ranges: vec![],
    });
    assert!(snapshot.matches(&geometry), "unchanged skin pose");
    geometry.deformation.as_mut().unwrap().ranges.push(0..3);
    assert!(!snapshot.matches(&geometry), "changed skin pose");
    geometry.deformation.as_mut().unwrap().ranges.clear();
    geometry.deformation.as_mut().unwrap().base_generation = 0;
    assert!(
        !snapshot.matches(&geometry),
        "missing intermediate generation"
    );
    geometry.generation = 1;
    geometry.instances[0].world_from_local[3][0] = -0.0;
    assert!(
        !snapshot.matches(&geometry),
        "transform comparison preserves signed zero"
    );
    geometry.instances[0].world_from_local = Mat4::IDENTITY.to_cols_array_2d();
    geometry.instances.push(geometry.instances[0]);
    assert!(!snapshot.matches(&geometry), "instance insertion");
}

#[test]
fn moving_to_stationary_flow_rebuilds_once_then_reuses_exact_correspondence() {
    let mut geometry = geometry();
    let mut snapshot = Snapshot::new(&geometry);
    let mut stationary_pair = false;
    let mut retained = Surfaces::default();
    let mut builds = 0;
    for translation in [0., 0., 0.5, 0.5, 0.5, 0.5, 1., 1., 1.] {
        geometry.instances[0].world_from_local =
            Mat4::from_translation(Vec3::new(translation, 0., 0.)).to_cols_array_2d();
        let original = Snapshot::new(&geometry);
        let expected = snapshot.correspondence(&original);
        let unchanged = snapshot.matches(&geometry);
        if !(unchanged && stationary_pair) {
            retained = snapshot.correspondence(if unchanged { &snapshot } else { &original });
            builds += 1;
        }
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&retained.transforms),
            bytemuck::cast_slice::<_, u8>(&expected.transforms)
        );
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&retained.vertices),
            bytemuck::cast_slice::<_, u8>(&expected.vertices)
        );
        stationary_pair = unchanged;
        snapshot = original;
    }
    assert_eq!(
        builds, 5,
        "moving -> stationary must discard the preceding moving pair"
    );
}

#[test]
fn stationary_shortcut_matches_the_full_pair_only_for_complete_spans() {
    let mut snapshot = Snapshot::new(&geometry());
    assert!(snapshot.fully_tracked());
    let reference = snapshot.correspondence(&snapshot);
    assert_eq!(
        bytemuck::cast_slice::<_, u8>(&snapshot.pair_with_self(true).vertices),
        bytemuck::cast_slice::<_, u8>(&reference.vertices),
    );
    for incomplete in [0..2, 1..3] {
        snapshot.topology[0].vertices = incomplete;
        assert!(!snapshot.fully_tracked());
        assert!(snapshot
            .correspondence(&snapshot)
            .vertices
            .iter()
            .any(|v| v.valid() == 0.));
    }
    snapshot.topology.clear();
    assert!(!snapshot.fully_tracked());
}

#[test]
fn adjoining_exposures_match_instances_by_entity_and_keep_raster_coordinates_local() {
    let mut g = geometry();
    g.instances[0].world_from_local =
        Mat4::from_rotation_translation(Quat::from_rotation_y(1.12), Vec3::new(2.3, -0.41, 4.13))
            .to_cols_array_2d();
    g.vertices.extend(vec![
        Vertex {
            instance: 1,
            ..g.vertices[0]
        };
        3
    ]);
    g.instances.push(Instance {
        world_from_local: Mat4::from_scale(Vec3::splat(2.)).to_cols_array_2d(),
        ..g.instances[0]
    });
    g.topology.push(ObjectTopology {
        vertices: 3..6,
        entity: World::new().spawn_empty().id(),
        ..g.topology[0].clone()
    });
    let source = Snapshot::new(&g);
    g.topology.swap(0, 1);
    g.topology[0].vertices = 0..3;
    g.topology[0].indices_hash += 1;
    g.topology[1].vertices = 3..6;
    g.instances.swap(0, 1);
    g.instances[1].world_from_local[3][0] += 1.;
    g.vertices[3].position = [0.4, 2., -1.];
    let target = Snapshot::new(&g);
    let pair = source.correspondence(&target);
    assert_eq!(std::mem::size_of::<FlowVertex>(), 28);
    assert_eq!(pair.vertices[0].instance, 0);
    assert_eq!(pair.vertices[0].source, [1., 2., 3.]);
    assert_eq!(pair.vertices[0].target, g.vertices[3].position);
    assert!(pair.vertices[..3].iter().all(|v| v.valid() == 1.));
    assert!(pair.vertices[3..].iter().all(|v| v.valid() == 0.));
    let world = pair.into_world(true, true);
    let matrix = Mat4::from_cols_array_2d(&g.instances[1].world_from_local);
    let mut previous = matrix;
    previous.w_axis.x -= 1.;
    assert_eq!(
        world[0].source,
        previous.transform_point3(Vec3::new(1., 2., 3.)).to_array()
    );
    assert_eq!(
        world[0].target,
        matrix
            .transform_point3(Vec3::from_array(g.vertices[3].position))
            .to_array()
    );
    assert_eq!(world[3].source, [2., 4., 6.]);
    assert_eq!(world[3].valid(), 0.);
}
