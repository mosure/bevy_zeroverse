use super::*;
use crate::scene::procedural_indoor::{
    floorplan,
    layout::{IndoorManifest, ObjectKind},
};

pub(super) fn camera_path(scene: &IndoorManifest, index: usize) -> Vec<[f32; 3]> {
    let rotation = Quat::from_rotation_y(scene.world_yaw);
    scene.cameras.get(index).map_or_else(Vec::new, |c| {
        (0..=32)
            .map(|i| (rotation * c.transform_at(i as f32 / 32.).translation).to_array())
            .collect()
    })
}
fn rectangle(lo: Vec3, hi: Vec3) -> Vec<Vec3> {
    vec![
        lo,
        Vec3::new(hi.x, lo.y, lo.z),
        Vec3::new(hi.x, lo.y, hi.z),
        Vec3::new(lo.x, lo.y, hi.z),
    ]
}
impl Schematic {
    /// Scene-local plans become world-space using the manifest's current yaw.
    /// Planned cameras are convenient for CPU-only audits; `Sample::schematic`
    /// replaces them with recorded capture matrices and skeletons.
    pub fn from_manifest(scene: &IndoorManifest, progress: f32) -> Result<Self, String> {
        Self::with_door_leaves(scene, progress, |_, _, _| {})
    }
    pub(super) fn with_door_leaves(
        scene: &IndoorManifest,
        progress: f32,
        mut door_leaf: impl FnMut(usize, usize, usize),
    ) -> Result<Self, String> {
        if !progress.is_finite() || !(0. ..=1.).contains(&progress) {
            return Err("schematic progress must be in 0..=1".into());
        }
        if !scene.world_yaw.is_finite()
            || !scene.room_size.is_finite()
            || scene.room_size.min_element() <= 0.
        {
            return Err("invalid schematic room extent".into());
        }
        if scene.envelope.as_ref().is_some_and(|e| {
            e.footprint.len() < 3 || e.walls.iter().any(|w| w.edge >= e.footprint.len())
        }) {
            return Err("invalid schematic envelope edges".into());
        }
        let rotation = Quat::from_rotation_y(scene.world_yaw);
        let mut footprints = vec![];
        let mut add = |label: String, id, kind, points: Vec<Vec3>| {
            footprints.push(Footprint {
                label,
                instance_id: id,
                kind,
                points: points
                    .into_iter()
                    .map(|p| (rotation * p).to_array())
                    .collect(),
            });
            footprints.len() - 1
        };
        let half = scene.room_size * 0.5;
        let floor = scene.envelope.as_ref().map_or_else(
            || {
                rectangle(
                    Vec3::new(-half.x, 0., -half.z),
                    Vec3::new(half.x, 0., half.z),
                )
            },
            |e| {
                e.footprint
                    .iter()
                    .map(|p| Vec3::new(p.x, 0., p.y))
                    .collect()
            },
        );
        add(
            "Primary room".into(),
            None,
            FootprintKind::Floor,
            floor.clone(),
        );
        if let Some(e) = &scene.envelope {
            for p in &e.floor_patches {
                add(
                    format!("{:+.2} m", p.height),
                    None,
                    FootprintKind::Level,
                    rectangle(
                        Vec3::new(p.min.x, p.height, p.min.y),
                        Vec3::new(p.max.x, p.height, p.max.y),
                    ),
                );
            }
            if let Some(m) = &e.mezzanine {
                let p = &m.deck;
                add(
                    format!("Mezzanine +{:.2} m", p.height),
                    None,
                    FootprintKind::Mezzanine,
                    rectangle(
                        Vec3::new(p.min.x, p.height, p.min.y),
                        Vec3::new(p.max.x, p.height, p.max.y),
                    ),
                );
                for (lo, hi) in m.stair_boxes() {
                    add("Step".into(), None, FootprintKind::Level, rectangle(lo, hi));
                }
            }
            for p in &e.pillars {
                add(
                    "Column".into(),
                    None,
                    FootprintKind::Wall,
                    (0..p.sides.max(3))
                        .map(|i| {
                            let a = i as f32 / p.sides.max(3) as f32 * std::f32::consts::TAU;
                            Vec3::new(
                                p.center.x + p.radius * a.cos(),
                                0.,
                                p.center.y + p.radius * a.sin(),
                            )
                        })
                        .collect(),
                );
            }
        }
        // Draw perimeter as separate edges so openings can overwrite it cleanly.
        for i in 0..floor.len() {
            if let Some((e, frontage)) = scene
                .envelope
                .as_ref()
                .and_then(|e| e.open_frontage(i).map(|f| (e, f)))
            {
                let half_span = floor[i].distance(floor[(i + 1) % floor.len()]) * 0.5;
                let tf = e.wall_transform(i);
                let segment = |lo, hi, y| {
                    vec![
                        tf.transform_point(Vec3::new(lo, y, 0.)),
                        tf.transform_point(Vec3::new(hi, y, 0.)),
                    ]
                };
                let mut x = -half_span;
                for bay in &frontage.bays_m {
                    if x < bay.x {
                        add(
                            "Masonry pier".into(),
                            None,
                            FootprintKind::Wall,
                            segment(x, bay.x, 0.),
                        );
                    }
                    add(
                        "Courtyard parapet".into(),
                        None,
                        FootprintKind::Parapet,
                        segment(bay.x, bay.y, frontage.sill_m),
                    );
                    x = bay.y;
                }
                if x < half_span {
                    add(
                        "Masonry pier".into(),
                        None,
                        FootprintKind::Wall,
                        segment(x, half_span, 0.),
                    );
                }
                continue;
            }
            add(
                "Envelope".into(),
                None,
                FootprintKind::Wall,
                vec![floor[i], floor[(i + 1) % floor.len()]],
            );
        }
        if let Some(e) = &scene.envelope {
            for w in &e.walls {
                if let Some(f) = &w.facade {
                    let t = e.wall_transform(w.edge);
                    for opening in &f.openings {
                        add(
                            "Window".into(),
                            None,
                            FootprintKind::Window,
                            vec![
                                t.transform_point(Vec3::new(opening.min.x, opening.min.y, 0.)),
                                t.transform_point(Vec3::new(opening.max.x, opening.min.y, 0.)),
                            ],
                        );
                    }
                }
            }
            // The shared wall's openings use the same metric spans as construction.
            for (lo, hi) in [
                (
                    -half.x + 0.10,
                    scene.door_x - scene.entry_width() * 0.5 - 0.05,
                ),
                (
                    scene.door_x + scene.entry_width() * 0.5 + 0.05,
                    half.x - 0.10,
                ),
            ] {
                if hi - lo > 0.18 {
                    add(
                        "Interior glazing".into(),
                        None,
                        FootprintKind::Window,
                        vec![Vec3::new(lo, 0.05, half.z), Vec3::new(hi, 0.05, half.z)],
                    );
                }
            }
            // Shared wall has a glass facade with a primary-room doorway.
            add(
                "Door".into(),
                None,
                FootprintKind::Door,
                vec![
                    Vec3::new(scene.door_x - scene.entry_width() * 0.5 + 0.022, 0., half.z),
                    Vec3::new(scene.door_x + scene.entry_width() * 0.5 - 0.022, 0., half.z),
                ],
            );
        }
        for (lo, hi) in floorplan::obstacles(scene) {
            add(
                "Partition".into(),
                None,
                FootprintKind::Wall,
                rectangle(lo, hi),
            );
        }
        for door in scene.door_installations() {
            for (leaf_index, leaf) in door.leaves().into_iter().enumerate() {
                let points = rectangle(-leaf.size * 0.5, leaf.size * 0.5)
                    .into_iter()
                    .map(|p| leaf.transform.transform_point(p).with_y(0.))
                    .collect();
                let footprint = add(
                    format!("Door {} {:?}", door.id, door.program.mechanism),
                    None,
                    FootprintKind::Door,
                    points,
                );
                door_leaf(footprint, door.id, leaf_index);
            }
        }
        // This is a floor plan, not a reflected ceiling plan. Bounding boxes of
        // sparse overhead fixtures (especially strands/fans) are not occupied
        // floor polygons and would obscure the furniture and camera paths.
        // Keep wall equipment and supported clutter, with their stable IDs.
        let mut objects: Vec<_> = scene
            .objects
            .iter()
            .filter(|o| {
                !o.neighbor
                    && !matches!(
                        o.kind,
                        ObjectKind::CeilingPendant
                            | ObjectKind::CeilingFan
                            | ObjectKind::StringLights
                            | ObjectKind::FireDetector
                            | ObjectKind::SecurityCamera
                            | ObjectKind::WirelessAccessPoint
                            | ObjectKind::CeilingMicrophoneArray
                    )
            })
            .collect();
        objects.sort_by(|a, b| a.position.y.total_cmp(&b.position.y).then(a.id.cmp(&b.id)));
        for o in objects {
            let points = rectangle(
                -o.size * Vec3::new(0.5, 0., 0.5),
                o.size * Vec3::new(0.5, 0., 0.5),
            )
            .into_iter()
            .map(|p| o.transform().transform_point(p))
            .collect();
            add(
                format!("{:?} {}", o.kind, o.id),
                Some(o.id),
                if o.kind == ObjectKind::Plant {
                    FootprintKind::Plant
                } else if o.solid {
                    FootprintKind::Furniture
                } else {
                    FootprintKind::Prop
                },
                points,
            );
        }
        let cameras = scene
            .cameras
            .iter()
            .enumerate()
            .map(|(i, c)| {
                Ok(Camera {
                    label: format!("C{i}"),
                    world_from_view: (Mat4::from_quat(rotation)
                        * c.transform_at(progress).to_matrix())
                    .to_cols_array_2d(),
                    fov_y: c.fov_degrees.to_radians(),
                    aspect: c.aspect(scene.camera_aspect_ratio),
                    principal_point_offset: c.principal_point_offset,
                    calibration: c
                        .fisheye
                        .map(|lens| {
                            lens.calibration(
                                c.output_extent.map_or(
                                    [(scene.camera_aspect_ratio * 1024.).round() as u32, 1024],
                                    |e| e.size(),
                                ),
                                c.principal_point_offset.unwrap_or_default().to_array(),
                            )
                        })
                        .transpose()?,
                    path: camera_path(scene, i),
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let poses = scene
            .humans
            .iter()
            .map(|h| Pose {
                label: format!("P{}", h.id),
                joints: vec![(rotation * h.position).to_array()],
                parents: vec![-1],
            })
            .collect();
        Ok(Self {
            schema_version: 1,
            seed: scene.seed,
            trajectory_progress: progress,
            time_seconds: None,
            footprints,
            cameras,
            poses,
        })
    }
}
