use super::*;

#[test]
fn timber_charts_preserve_support_area_edge_grain_and_metric_tangents() {
    use crate::scene::procedural_indoor::geometry::Geometry;
    let mut band_counts = std::collections::BTreeSet::new();
    for seed in 0..128 {
        for size in [Vec3::new(1.1, 0.77, 2.7), Vec3::new(2.7, 0.77, 1.1)] {
            let mut o = object(ObjectKind::Table, seed);
            o.size = size;
            let p = parameters(&o);
            let outline = outline(&o);
            let tf = Transform::from_xyz(0., size.y - p.top_thickness * 0.5, 0.);
            let mut old = Geometry::default();
            old.profile_slab(&outline, p.top_thickness, p.edge_bevel, tf);
            let mut g = Geometry::default();
            TimberProgram::sample(o.seed).build(&mut g, &o, &p, &outline, tf, 0);
            let area = |g: &Geometry| {
                g.indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .filter(|t| g.normals[t[0] as usize][1] > 0.99999)
                    .map(|t| {
                        let [p, q, r] = t.map(|i| Vec3::from_array(g.positions[i as usize]));
                        (q - p).cross(r - p).y * 0.5
                    })
                    .sum::<f32>()
            };
            assert!((area(&g) - area(&old)).abs() < 2e-5);
            let along = if size.x > size.z {
                Vec2::NEG_X
            } else {
                Vec2::Y
            };
            for t in g.indices.as_chunks::<3>().0 {
                let [a, b, c] = t.map(|i| i as usize);
                if g.normals[a][1] < 0.99999 {
                    continue;
                }
                let pos = |i| Vec3::from_array(g.positions[i]).xz();
                for v in [b, c] {
                    assert!(
                        (g.uvs[v][1] - g.uvs[a][1] - (pos(v) - pos(a)).dot(along)).abs() < 1e-5
                    );
                }
            }
            let sides = |g: &Geometry| {
                g.normals
                    .iter()
                    .enumerate()
                    .filter_map(|(i, n)| {
                        (n[1].abs() < 0.99999).then_some((g.positions[i], g.uvs[i]))
                    })
                    .collect::<Vec<_>>()
            };
            let a = sides(&old);
            let b = sides(&g);
            assert_eq!(a.len(), b.len());
            for ((pa, [distance, h]), (pb, uv)) in a.into_iter().zip(b) {
                assert_eq!(pa, pb);
                assert_eq!(uv, [h, -distance]);
            }
            band_counts.insert(g.positions.len());
        }
    }
    assert!(band_counts.len() > 10);
}
#[test]
fn workstation_frames_ground_both_feet_preserve_knee_space_and_cover_the_mesh() {
    let mut with_screen = 0;
    let mut open = 0;
    for seed in 0..96 {
        let mut o = object(ObjectKind::Desk, seed);
        o.size = Vec3::new(1.35, 0.74, 0.68);
        let recipe = parameters(&o);
        let Some(frame) = &recipe.workstation else {
            continue;
        };
        let mesh = super::super::build_object(&o);
        let solid = Clearance::new(&o);
        let (lo, hi) = mesh.bounds();
        assert!(lo.y.abs() < 1e-5 && (hi.y - o.size.y).abs() < 1e-5);
        assert!(
            lo.xz().cmpge(-o.size.xz() * 0.501).all() && hi.xz().cmple(o.size.xz() * 0.501).all()
        );
        let feet: Vec<_> = mesh
            .parts
            .iter()
            .filter(|((s, _), _)| *s == Surface::Rubber)
            .flat_map(|(_, g)| &g.positions)
            .filter(|p| p[1].abs() < 1e-5)
            .collect();
        for x in [-1., 1.] {
            for z in [-1., 1.] {
                assert!(feet.iter().any(|p| p[0] * x > 0.10 && p[2] * z > 0.10));
            }
        }
        assert!(!solid.hits_box(
            Vec3::new(-0.14, 0.22, 0.09),
            Vec3::new(0.14, 0.52, 0.32),
            0.01
        ));
        if let Some(panel) = &frame.modesty {
            with_screen += 1;
            assert!((0.16..0.38).contains(&panel.drop_m));
        } else {
            open += 1;
        }
        super::super::audit::check(&o, &mesh).unwrap();
        for g in mesh.parts.values() {
            for &p in &g.positions {
                let p = Vec3::from_array(p);
                assert!(
                    solid.hits_capsule(p, p, 0.00002),
                    "missing desk geometry {seed}/{p}"
                );
            }
        }
    }
    assert!(with_screen > 12 && open > 12);
}
#[test]
fn boardroom_panel_mesh_covers_its_calibrated_support_outline() {
    use crate::scene::procedural_indoor::envelope::polygon;
    for seed in 0..48 {
        let mut o = object(ObjectKind::Table, seed);
        o.variant = BOARDROOM_VARIANT;
        for (width, length) in [(2.05, 5.3), (4.8, 12.6), (13.8, 5.6)] {
            o.size = Vec3::new(width, 0.75, length);
            let recipe = parameters(&o);
            let outline = outline(&o);
            let mut a = Assembly::default();
            conference::joined_top(
                &mut a,
                &o,
                &recipe,
                &outline,
                &top::TopStock::sample(&o, &recipe, REGISTERED_SHEET_VERSION),
            );
            let mut area = 0.;
            for top in a.parts.values() {
                assert!(top
                    .normals
                    .iter()
                    .all(|n| Vec3::from_array(*n).is_normalized()));
                for triangle in top.indices.as_chunks::<3>().0 {
                    let [a, b, c] =
                        [0, 1, 2].map(|i| Vec3::from_array(top.positions[triangle[i] as usize]));
                    // An overhead ray also hits the upward-facing bevel. The only
                    // gaps in the leaf projection should be the physical join lines.
                    area += (b - a).cross(c - a).y.max(0.) * 0.5;
                }
            }
            let coverage = area / polygon::area(&outline);
            assert!(
                (0.995..=1.0001).contains(&coverage),
                "{seed}/{width}/{length}: {coverage}"
            );
            assert!(support_bay_count(&o) >= 3);
        }
    }
}

#[test]
fn laminate_edges_partition_the_original_slab_and_keep_faceted_sheets_in_register() {
    fn triangles(g: &Geometry) -> impl Iterator<Item = [[u32; 3]; 3]> + '_ {
        g.indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| t.map(|i| g.positions[i as usize].map(f32::to_bits)))
    }
    let o = object(ObjectKind::Desk, 901);
    let mut p = parameters(&o);
    p.top_surface = Surface::Plastic;
    let outline = outline(&o);
    let tf = Transform::from_xyz(0.32, 0.74, -0.61);
    let mut original = Geometry::default();
    original.profile_slab(&outline, p.top_thickness, p.edge_bevel, tf);
    let mut prior: Vec<_> = triangles(&original).collect();
    prior.sort_unstable();
    for timber_lip in [false, true] {
        let mut a = Assembly::default();
        let label = super::super::super::materials::worktop_finish::table_label(&o, p.top_surface);
        top::TopStock::Sheet {
            label: label.clone(),
            cut: SheetCut {
                face_origin_m: Vec2::ZERO,
                back_origin_m: Vec2::ZERO,
                band_origin_m: Vec2::ZERO,
                heading_rad: 0.,
                match_leaves: true,
                edge: if timber_lip {
                    SheetEdge::TimberLip
                } else {
                    SheetEdge::BondedBand
                },
            },
        }
        .build(&mut a, &o, &p, &outline, tf, 0);
        let mut present: Vec<_> = a.parts.values().flat_map(triangles).collect();
        present.sort_unstable();
        assert_eq!(present, prior);
        assert_eq!(a.parts.len(), if timber_lip { 2 } else { 1 });
        let face = &a.parts[&(Surface::Plastic, label.into_owned())];
        for ((point, normal), uv) in face.positions.iter().zip(&face.normals).zip(&face.uvs) {
            if normal[1].abs() > 0.99999 {
                assert!(
                    Vec3::from_array(*point)
                        .xz()
                        .distance(Vec2::from_array(*uv))
                        < 1e-5
                );
            }
        }
    }
}

#[test]
fn long_conference_frames_remain_bounded_grounded_and_in_the_clearance_oracle() {
    let mut styles = std::collections::BTreeSet::new();
    let mut counts = std::collections::BTreeSet::new();
    for seed in 0..96 {
        for size in [
            Vec3::new(1.1, 0.72, 3.1),
            Vec3::new(1.6, 0.78, 5.8),
            Vec3::new(9.2, 0.75, 2.4),
        ] {
            let mut o = object(ObjectKind::Table, seed);
            o.size = size;
            let p = parameters(&o);
            styles.insert(p.bay_style);
            counts.insert(support_bay_count(&o));
            let mesh = super::super::build_object(&o);
            let (lo, hi) = mesh.bounds();
            assert!(
                lo.cmpge(Vec3::new(-size.x * 0.5, -0.001, -size.z * 0.5) - Vec3::splat(1e-6))
                    .all(),
                "{seed}/{size}: {lo}"
            );
            assert!(
                hi.cmple(Vec3::new(size.x * 0.5, size.y + 0.004, size.z * 0.5) + Vec3::splat(1e-6))
                    .all(),
                "{seed}/{size}: {hi}"
            );
            assert!(lo.y.abs() < 1e-5, "grounded {seed}");
            let solid = Clearance::new(&o);
            super::super::audit::check(&o, &mesh).unwrap_or_else(|e| panic!("{seed}/{size}: {e}"));
            for part in mesh.parts.values() {
                for p in &part.positions {
                    let p = Vec3::from_array(*p);
                    assert!(
                        solid.hits_capsule(p, p, 0.0001),
                        "missing structure {seed}: {p}"
                    );
                }
            }
        }
    }
    assert_eq!(styles.len(), 6);
    assert!(counts.len() >= 4);
}

fn object(kind: ObjectKind, seed: u64) -> IndoorObject {
    IndoorObject {
        finish_seed: None,
        id: 0,
        kind,
        position: Vec3::ZERO,
        size: Vec3::new(1.4, 0.74, 2.4),
        yaw: 0.,
        variant: 0,
        seed,
        solid: true,
        support: None,
        neighbor: false,
        interaction_target: None,
        cable_path: None,
        cable_target: None,
        cable_target_socket: None,
    }
}
#[test]
fn service_covers_leave_the_supported_plane_clear() {
    let mut moved = 0;
    for kind in [ObjectKind::Desk, ObjectKind::Table] {
        for seed in 0..64 {
            let mut o = object(kind, seed);
            o.size = Vec3::new(1.55, 0.74, 0.86);
            let mut old = Assembly::default();
            let mut current = Assembly::default();
            build(&mut old, &o, 451);
            build(&mut current, &o, bevy_zeroverse_capture::GENERATOR_VERSION);
            if old.bounds().1.y > o.size.y + 0.001 {
                moved += 1;
                assert!(current.bounds().1.y <= o.size.y + 1e-5, "{kind:?}/{seed}");
                let triangles =
                    |a: &Assembly| a.parts.values().map(|g| g.indices.len() / 3).sum::<usize>();
                let mut relocated = Assembly::default();
                build(&mut relocated, &o, 452);
                assert!(relocated.bounds().1.y <= o.size.y + 1e-5);
                assert_eq!(triangles(&relocated), triangles(&old));
            }
        }
    }
    assert!(moved > 10);
}

#[test]
fn structural_clearance_encloses_all_rendered_support_families() {
    let mut families = std::collections::BTreeSet::new();
    for seed in 0..96 {
        for kind in [
            ObjectKind::Desk,
            ObjectKind::Table,
            ObjectKind::CoffeeTable,
            ObjectKind::SideTable,
        ] {
            let mut o = object(kind, seed);
            if kind == ObjectKind::CoffeeTable {
                o.size = Vec3::new(1.5, 0.4, 0.75);
            }
            families.insert(parameters(&o).support);
            let c = Clearance::new(&o);
            let mesh = super::super::build_object(&o);
            let top = outline(&o);
            for p in mesh.parts.values().flat_map(|g| &g.positions) {
                let p = Vec3::from_array(*p);
                if p.y > o.size.y + 0.0002 {
                    assert!(
                        supports_outline(&top, p.xz(), p.xz(), 0.),
                        "unsupported grommet {seed}: {p}"
                    );
                }
                assert!(
                    c.hits_capsule(p, p, 0.00002),
                    "{kind:?} seed={seed} vertex={p}"
                );
            }
        }
    }
    assert_eq!(families.len(), 11);
}
#[test]
fn chair_clearance_bounds_rendered_shell_arms_and_bases() {
    for family in 0..super::super::chairs::FAMILIES {
        for seed in 0..64 {
            let mut o = object(ObjectKind::Chair, seed);
            o.variant = family;
            o.size = Vec3::new(
                0.68,
                if family == 6 {
                    0.48
                } else if family == 7 {
                    0.79
                } else {
                    1.35
                },
                0.68,
            );
            let boxes = super::super::chairs::clearance_boxes(&o);
            let mesh = super::super::build_object(&o);
            for p in mesh.parts.values().flat_map(|g| &g.positions) {
                let p = Vec3::from_array(*p);
                assert!(
                    boxes
                        .iter()
                        .any(|&(a, b)| p.cmpge(a - Vec3::splat(0.003)).all()
                            && p.cmple(b + Vec3::splat(0.003)).all()),
                    "family={family} seed={seed} vertex={p} boxes={boxes:?}"
                );
            }
        }
    }
}
#[test]
fn top_leg_and_pedestal_collisions_are_not_waived_for_tucked_chairs() {
    use super::super::super::layout::furniture_overlap;
    let mut table = object(ObjectKind::Table, 0);
    table.seed = (0..100)
        .find(|&seed| {
            table.seed = seed;
            parameters(&table).support == 2
        })
        .unwrap();
    let mut chair = object(ObjectKind::Chair, 0);
    chair.id = 1;
    chair.size = Vec3::new(0.68, 0.48, 0.68);
    chair.variant = 6;
    chair.interaction_target = Some(0);
    chair.position = Vec3::new(0., 0., table.size.z * 0.5 + 0.10);
    assert!(
        !furniture_overlap(&table, &chair, 0.008),
        "backless seat should fit under the overhang"
    );
    chair.position.y = table.size.y - 0.47;
    assert!(
        furniture_overlap(&table, &chair, 0.008),
        "raised seat intersects slab"
    );
    chair.position = Vec3::ZERO;
    assert!(
        furniture_overlap(&table, &chair, 0.008),
        "base/pedestal must block the chair"
    );
    let c = Clearance::new(&table);
    assert!(c.hits_capsule(Vec3::new(0., 0.3, 0.), Vec3::new(0., 0.5, 0.), 0.07));
    assert!(c.hits_capsule(Vec3::new(0., 0.8, 1.), Vec3::new(0., 0.6, 1.), 0.04));
}

#[test]
fn support_programs_remain_grounded_bounded_and_non_degenerate_at_small_sizes() {
    let mut scene = super::super::super::layout::IndoorManifest::generate_with_humans(
        17,
        super::super::super::layout::IndoorLayout::Mixed,
        0.5,
        0,
        0.,
    )
    .unwrap();
    scene.objects.clear();
    for seed in 0..96 {
        for (kind, size) in [
            (ObjectKind::SideTable, Vec3::new(0.45, 0.52, 0.45)),
            (ObjectKind::CoffeeTable, Vec3::new(0.80, 0.36, 0.60)),
            (ObjectKind::Table, Vec3::new(1.1, 0.74, 3.4)),
            (ObjectKind::Desk, Vec3::new(1.4, 0.74, 0.70)),
        ] {
            let mut o = object(kind, seed);
            o.size = size;
            o.id = scene.objects.len();
            let assembly = super::super::build_object(&o);
            let (lo, hi) = assembly.bounds();
            assert!(
                lo.cmpge(Vec3::new(-size.x * 0.5, -0.003, -size.z * 0.5) - Vec3::splat(1e-5))
                    .all(),
                "{kind:?}/{seed}: {lo:?}"
            );
            assert!(
                hi.cmple(Vec3::new(size.x * 0.5, size.y + 0.004, size.z * 0.5) + Vec3::splat(1e-5))
                    .all(),
                "{kind:?}/{seed}: {hi:?}"
            );
            assert!(lo.y <= 0.002, "grounded {kind:?}/{seed}: {lo:?}");
            scene.objects.push(o);
        }
    }
    super::super::super::validation::validate_geometry(&scene).unwrap();
}

#[test]
fn trestle_stretchers_physically_connect_to_end_frames() {
    #[derive(Default)]
    struct Rods(Vec<(Vec3, Vec3, f32)>);
    impl StructureSink for Rods {
        type Part = Self;
        fn part(&mut self, _: Surface, _: &str) -> &mut Self {
            self
        }
    }
    impl PartSink for Rods {
        fn cuboid(&mut self, _: Vec3, _: f32, _: Transform) {}
        fn cylinder(&mut self, _: f32, _: f32, _: Transform) {}
        fn lathe(&mut self, _: &[(f32, f32)], _: u32, _: Transform) {}
        fn rod(&mut self, a: Vec3, b: Vec3, r: f32) {
            self.0.push((a, b, r));
        }
        fn tube(&mut self, p: &[Vec3], r: f32, _: u32) {
            for points in p.windows(2) {
                self.rod(points[0], points[1], r);
            }
        }
    }
    for seed in 0..128 {
        let o = object(ObjectKind::Table, seed);
        let mut p = parameters(&o);
        p.support = 6;
        let mut rods = Rods::default();
        build_structure(
            &mut rods,
            &o,
            &p,
            &outline(&o),
            bevy_zeroverse_capture::GENERATOR_VERSION,
        );
        let rails: Vec<_> = rods
            .0
            .iter()
            .enumerate()
            .filter(|(_, (a, b, _))| (a.y - b.y).abs() < 1e-6 && a.y < o.size.y * 0.60)
            .collect();
        assert_eq!(rails.len(), 3);
        for (index, &(a, b, radius)) in rails {
            for endpoint in [a, b] {
                assert!(
                    rods.0.iter().enumerate().any(|(other, &(c, d, r))| {
                        if other == index {
                            return false;
                        }
                        let delta = d - c;
                        let closest = c + delta
                            * ((endpoint - c).dot(delta) / delta.length_squared()).clamp(0., 1.);
                        endpoint.distance(closest) <= radius + r + 1e-5
                    }),
                    "disconnected trestle rail seed={seed}, endpoint={endpoint}"
                );
            }
        }
    }
}

#[test]
fn rounded_polygon_top_blends_keep_convex_supported_sampling_domains() {
    use super::super::super::envelope::polygon;
    let mut sides = std::collections::BTreeSet::new();
    for seed in 0..1024 {
        for size in [Vec3::new(0.45, 0.52, 0.45), Vec3::new(1.1, 0.74, 3.4)] {
            let mut o = object(ObjectKind::Table, seed);
            o.size = size;
            let p = parameters(&o);
            if p.polygon_blend > 0. {
                sides.insert(p.polygon_sides);
            }
            let top = outline(&o);
            assert!(polygon::contains(&top, Vec2::ZERO, 0.), "fan origin {seed}");
            for i in 0..top.len() {
                let edge = top[(i + 1) % top.len()] - top[i];
                let next = top[(i + 2) % top.len()] - top[(i + 1) % top.len()];
                assert!(edge.perp_dot(next) >= -1e-6, "concave {seed}/{size}");
                assert!(edge.length() > 1e-5, "degenerate boundary {seed}");
                assert!((top[i].abs() - size.xz() * 0.5).max_element() <= 1e-5);
            }
            // Corners outside the true outline must never be accepted as a
            // support merely because they lie inside the table's AABB.
            for x in [-0.49, 0., 0.49] {
                for z in [-0.49, 0., 0.49] {
                    let point = Vec2::new(size.x * x, size.z * z);
                    if supports(&o, point, point, 0.) {
                        assert!(polygon::contains(&top, point, 0.));
                    }
                }
            }
        }
    }
    assert_eq!(sides.len(), 6);
}

#[test]
fn classroom_table_mesh_support_and_clearance_follow_the_same_trapezoid() {
    let mut bands = std::collections::BTreeSet::new();
    for seed in 0..64 {
        let mut t = object(ObjectKind::Table, seed);
        t.size = Vec3::new(1.45, 0.735, 0.72);
        t.variant = CLASSROOM_VARIANT;
        t.finish_seed = Some(seed);
        let spec = classroom_table(&t).unwrap();
        bands.insert(spec.band);
        let poly = outline(&t);
        assert_eq!(poly.len(), 20);
        assert!((0..poly.len()).all(|i| {
            let a = poly[i];
            let b = poly[(i + 1) % poly.len()];
            let c = poly[(i + 2) % poly.len()];
            (b - a).perp_dot(c - b) > 0.
        }));
        let half = 0.5 * t.size.xz();
        let lip = Vec2::new(half.x * 0.82, -half.y * 0.85);
        let cut = Vec2::new(half.x * 0.89, half.y * 0.85);
        assert!(supports(&t, lip, lip, 0.));
        assert!(!supports(&t, cut, cut, 0.));
        let solid = Clearance::new(&t);
        for (point, expected) in [(lip, true), (cut, false)] {
            let contact = Vec3::new(point.x, t.size.y - 0.008, point.y);
            assert_eq!(solid.hits_box(contact, contact, 0.), expected);
        }
        let a = super::super::build_object(&t);
        let check = super::super::audit::check(&t, &a).unwrap();
        assert!(check.min_y_m.abs() < 1e-6 && check.triangles < 1800);
        for ((_, label), mesh) in &a.parts {
            assert_eq!(super::super::part_label(label), "table");
            for &vertex in &mesh.positions {
                let v = Vec3::from_array(vertex);
                assert!(solid.hits_box(v, v, 0.001), "{v:?} in {}", t.seed);
            }
        }
    }
    assert_eq!(bands.len(), 4);
}

#[test]
fn classroom_mates_require_a_real_coplanar_open_joint() {
    let mut a = object(ObjectKind::Table, 17);
    a.variant = CLASSROOM_VARIANT;
    a.size = Vec3::new(1.52, 0.74, 0.76);
    a.finish_seed = Some(812);
    a.yaw = 1.27;
    let back = Quat::from_rotation_y(a.yaw) * Vec3::NEG_Z;
    let mut b = a.clone();
    b.id = 7;
    b.seed = 27;
    b.yaw += PI;
    b.position = a.position + back * (a.size.z + 0.012);
    assert!(classroom_mates(&a, &b) && classroom_mates(&b, &a));
    assert_eq!(outline(&a), outline(&b));
    let mut skewed = b.clone();
    skewed.yaw += 0.0042;
    assert!(!classroom_mates(&a, &skewed) && !classroom_mates(&skewed, &a));
    for d in [-0.021, 0.080] {
        let mut wrong = b.clone();
        wrong.position += back * d;
        assert!(!classroom_mates(&a, &wrong));
    }
    for (rise, turn, stock) in [(0.035, 0., 812), (0., 0.25, 812), (0., 0., 811)] {
        let mut wrong = b.clone();
        wrong.position.y += rise;
        wrong.yaw += turn;
        wrong.finish_seed = Some(stock);
        assert!(!classroom_mates(&a, &wrong));
    }
}

// Probe the actual frame through the centre of each rubber bearing, including
// the underside of the tubular bend. The overall bounds miss a floating leg.
fn supported_feet(a: &Assembly) -> usize {
    let rubber = a
        .parts
        .iter()
        .find(|((surface, _), _)| *surface == Surface::Rubber)
        .unwrap()
        .1;
    let mut seated = 0;
    for x in [-1., 1.] {
        for z in [-1., 1.] {
            let mut lo = Vec2::splat(f32::INFINITY);
            let mut hi = -lo;
            let mut top = 0f32;
            for v in &rubber.positions {
                let p = Vec3::from_array(*v);
                if p.x * x > 0. && p.z * z > 0. && p.y < 0.05 {
                    top = top.max(p.y);
                    if p.y.abs() < 1e-6 {
                        lo = lo.min(p.xz());
                        hi = hi.max(p.xz());
                    }
                }
            }
            assert!(lo.is_finite() && top > 0.);
            let hits = super::super::metalwork::vertical_intersections(
                a.parts
                    .iter()
                    .filter(|((s, _), _)| *s != Surface::Rubber)
                    .map(|(_, g)| g),
                (lo + hi) * 0.5,
            );
            if hits.len() >= 2 && hits[0] > 0. && hits[0] < top && hits[1] > top {
                seated += 1;
            }
        }
    }
    seated
}

#[test]
fn bearings_seat_on_the_actual_runner_raked_posts_and_panel_edges() {
    let mut missed = [0; 6];
    let mut now = 0;
    for seed in 0..32 {
        for size in [
            Vec3::new(0.45, 0.48, 0.45),
            Vec3::new(1.55, 0.74, 0.72),
            Vec3::new(2.7, 0.75, 1.14),
        ] {
            let mut o = object(ObjectKind::Table, seed);
            o.size = size;
            let mut p = parameters(&o);
            let poly = outline(&o);
            for style in [0, 1, 3, 4, 5] {
                p.support = style;
                let mut previous = Assembly::default();
                let mut current = Assembly::default();
                build_structure(&mut previous, &o, &p, &poly, FITTED_SUPPORT_VERSION - 1);
                build_structure(&mut current, &o, &p, &poly, FITTED_SUPPORT_VERSION);
                missed[style as usize] += 4 - supported_feet(&previous);
                assert_eq!(supported_feet(&current), 4, "{seed} {style} {size}");
                now += 4;
            }
        }
    }
    eprintln!("{now} bearings, previous missed axes by support {missed:?}");
    assert!(missed[3] > 0 && missed[4] > 0);
}

#[test]
fn workstations_use_fitted_stock_and_clear_both_edges_of_the_mount() {
    let mut products = std::collections::BTreeSet::new();
    let mut split = 0;
    let mut single = 0;
    let mut total = 0;
    for seed in 0..96 {
        for size in [
            Vec3::new(0.88, 0.93, 0.48),
            Vec3::new(1.68, 1.16, 0.78),
            Vec3::new(1.24, 0.72, 0.61),
        ] {
            let mut o = object(ObjectKind::Desk, seed);
            o.size = size;
            let p = parameters(&o);
            let Some(desk) = &p.workstation else {
                continue;
            };
            let poly = outline(&o);
            let version = bevy_zeroverse_capture::GENERATOR_VERSION;
            let fit = desk.installation(&o, version).unwrap();
            assert_eq!(desk.installation(&o, version), Some(fit));
            assert_eq!(desk.installation(&o, FITTED_SUPPORT_VERSION - 1), None);
            assert_eq!(fit.control.is_some(), is_raised_desk(&o));
            if let Some(control) = fit.control {
                products.insert((fit.oval, fit.inverted, fit.stages, control as u8));
            }
            if desk.modesty.is_some() {
                if fit.panel_gap_m > 0. {
                    split += 1;
                } else {
                    single += 1;
                }
            }
            let mut mesh = Assembly::default();
            build_structure(&mut mesh, &o, &p, &poly, version);
            assert_eq!(supported_feet(&mesh), 4, "{seed}/{size}");
            let solid = Clearance::new(&o);
            let mut keys = 0;
            let under = size.y - p.top_thickness - 0.012;
            for ((surface, _), g) in &mesh.parts {
                if *surface == Surface::Plastic {
                    keys += g.indices.len() / 36;
                }
                for &point in &g.positions {
                    let v = Vec3::from_array(point);
                    assert!(
                        solid.hits_capsule(v, v, 0.00002),
                        "clearance {seed} {size} {v}"
                    );
                    assert!(
                        v.y <= under + 0.0021
                            && v.y >= -1e-6
                            && v.xz().abs().cmple(size.xz() * 0.5001).all(),
                        "{seed}/{size} {v}"
                    );
                    if v.y > under {
                        assert!(
                            supports_outline(&poly, v.xz(), v.xz(), 0.),
                            "outside {seed}/{size} {v}"
                        );
                    }
                }
            }
            let expected = match fit.control {
                None => 0,
                Some(installation::Control::Rocker) => 1,
                Some(installation::Control::Pair) => 2,
                Some(installation::Control::Memory) => 5,
            };
            assert_eq!(keys, expected, "{seed}/{size}");
            total += 1;
        }
    }
    eprintln!(
        "{total} desks, {} raised combinations, {single} full & {split} split screens",
        products.len()
    );
    assert!(products.len() >= 18 && single > 10 && split > 10);
}

#[test]
fn changing_only_the_installation_changes_the_visible_foot_profile() {
    use super::super::metalwork::silhouette;
    let mut o = object(ObjectKind::Desk, 0);
    o.size = Vec3::new(1.36, 1.02, 0.62);
    let p = parameters(&o);
    let poly = outline(&o);
    let mut profiles = [
        std::collections::BTreeSet::new(),
        std::collections::BTreeSet::new(),
    ];
    let mut triangles = [0; 2];
    for seed in 0..64 {
        o.seed = seed;
        for (i, group) in profiles.iter_mut().enumerate() {
            let mut a = Assembly::default();
            build_structure(&mut a, &o, &p, &poly, FITTED_SUPPORT_VERSION - 1 + i as u32);
            group.insert(silhouette(&a));
            triangles[i] += a.parts.values().map(|g| g.indices.len() / 3).sum::<usize>();
        }
    }
    eprintln!(
        "desk base masks {}/{}, triangles {triangles:?}",
        profiles[0].len(),
        profiles[1].len()
    );
    assert_eq!(profiles[0].len(), 1);
    assert!(profiles[1].len() >= 32 && triangles[1] < triangles[0]);
}
