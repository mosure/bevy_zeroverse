use super::*;
use crate::scene::procedural_indoor::layout::{ArchitectureStyle, NEIGHBOR_DEPTH};

/// Rectangle complement, merged along each row. No intact wall is left behind
/// glazing, including when openings form ribbons or multiple vertical bands.
pub fn solid_rectangles(min: Vec2, max: Vec2, holes: &[WindowOpening]) -> Vec<(Vec2, Vec2)> {
    rectangles(min, max, holes, true)
}

/// Keep matching edges on both sides of every jamb and sill. A watertight
/// rendered substrate cannot rely on rasterizers snapping T-junctions alike.
pub(crate) fn solid_cells(min: Vec2, max: Vec2, holes: &[WindowOpening]) -> Vec<(Vec2, Vec2)> {
    rectangles(min, max, holes, false)
}

fn rectangles(
    min: Vec2,
    max: Vec2,
    holes: &[WindowOpening],
    merge_rows: bool,
) -> Vec<(Vec2, Vec2)> {
    let mut xs = vec![min.x, max.x];
    let mut ys = vec![min.y, max.y];
    for o in holes {
        if o.min.cmplt(max).all() && o.max.cmpgt(min).all() {
            xs.extend([o.min.x.clamp(min.x, max.x), o.max.x.clamp(min.x, max.x)]);
            ys.extend([o.min.y.clamp(min.y, max.y), o.max.y.clamp(min.y, max.y)]);
        }
    }
    for edges in [&mut xs, &mut ys] {
        edges.sort_by(f32::total_cmp);
        edges.dedup_by(|a, b| (*a - *b).abs() < 0.00001);
    }
    let mut result = Vec::new();
    for y in ys.windows(2) {
        let mut start = None;
        for (i, x) in xs.windows(2).enumerate() {
            let p = Vec2::new((x[0] + x[1]) * 0.5, (y[0] + y[1]) * 0.5);
            let solid = !holes
                .iter()
                .any(|o| p.cmpgt(o.min).all() && p.cmplt(o.max).all());
            if solid {
                start.get_or_insert(x[0]);
            }
            if (!merge_rows || !solid || i + 2 == xs.len()) && start.is_some() {
                let left = start.take().unwrap();
                let right = if solid { x[1] } else { x[0] };
                result.push((Vec2::new(left, y[0]), Vec2::new(right, y[1])));
            }
        }
    }
    result
}

fn part(
    a: &mut Assembly,
    tf: Transform,
    surface: Surface,
    label: &str,
    center: Vec3,
    size: Vec3,
    bevel: f32,
) {
    if size.min_element() <= 0.0001 {
        return;
    }
    a.part(surface, label).cuboid(
        size,
        bevel,
        Transform::from_translation(tf.transform_point(center)).with_rotation(tf.rotation),
    );
}

/// Existing surface panels/wainscot are clipped by the same rough openings.
pub fn clipped_wall_box(
    a: &mut Assembly,
    scene: &IndoorManifest,
    side: FacadeSide,
    surface: Surface,
    position: Vec3,
    size: Vec3,
    bevel: f32,
) {
    let Some(f) = scene.exterior.as_ref().and_then(|e| e.facade(side)) else {
        a.box_part(surface, "wall", position, size, bevel);
        return;
    };
    let p = side.local(scene.room_size, position);
    let size = if side == FacadeSide::Rear {
        size
    } else {
        Vec3::new(size.z, size.y, size.x)
    };
    for (lo, hi) in solid_rectangles(
        p.truncate() - size.truncate() * 0.5,
        p.truncate() + size.truncate() * 0.5,
        &f.openings,
    ) {
        part(
            a,
            side.transform(scene.room_size),
            surface,
            "wall",
            Vec3::new((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, p.z),
            Vec3::new(hi.x - lo.x, hi.y - lo.y, size.z),
            bevel,
        );
    }
}

pub(in super::super) fn shell(a: &mut Assembly, scene: &IndoorManifest) {
    let Some(exterior) = &scene.exterior else {
        return legacy::shell(a, scene);
    };
    let Vec3 { x: w, y: h, z: d } = scene.room_size;
    let (hx, hz, t) = (
        w * 0.5,
        d * 0.5,
        exterior
            .facades
            .iter()
            .map(Facade::wall_thickness_m)
            .fold(0.0_f32, f32::max),
    );
    for side in FacadeSide::ALL {
        let f = exterior.facade(side);
        let tf = side.transform(scene.room_size);
        let span = side.span(scene.room_size);
        let holes = f.map_or(&[][..], |f| f.openings.as_slice());
        if side == FacadeSide::Rear
            && f.is_none()
            && scene.architecture_style == ArchitectureStyle::Classic
        {
            super::super::details::rear_niche(a, scene);
        } else {
            let end = span * 0.5 + if side == FacadeSide::Rear { t } else { 0. };
            for (lo, hi) in solid_rectangles(Vec2::new(-end, 0.), Vec2::new(end, h), holes) {
                part(
                    a,
                    tf,
                    if scene.architecture_style == ArchitectureStyle::Industrial {
                        Surface::Concrete
                    } else {
                        Surface::Paint
                    },
                    "wall",
                    Vec3::new((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, -t * 0.5),
                    Vec3::new(hi.x - lo.x, hi.y - lo.y, t),
                    0.,
                );
            }
        }
        // Base trim also stops at full-height apertures.
        if let Some(trim) = super::super::trim::TrimProgram::for_scene(scene) {
            if let Some(section) = &trim.base {
                let openings = f.map_or_else(|| holes.to_vec(), Facade::trim_openings);
                let openings = super::super::trim::fitted_openings(scene, tf, section, &openings);
                super::super::trim::build(
                    a,
                    tf,
                    Vec2::new(
                        -span * 0.5 + trim.corner_reveal_m,
                        span * 0.5 - trim.corner_reveal_m,
                    ),
                    Vec2::splat(trim.joint_m),
                    section,
                    &openings,
                    false,
                );
            }
        } else {
            for (lo, hi) in solid_rectangles(
                Vec2::new(-span * 0.5, 0.),
                Vec2::new(span * 0.5, 0.13),
                holes,
            ) {
                part(
                    a,
                    tf,
                    Surface::WoodEdge,
                    "wall",
                    Vec3::new((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, 0.014),
                    Vec3::new(hi.x - lo.x, hi.y - lo.y, 0.024),
                    0.002,
                );
            }
        }
        if let Some(f) = f {
            glazing(a, scene, f);
        }
    }
    // The neighbor remains enclosed behind the internal +Z glass partition.
    a.box_part(
        Surface::Paint,
        "wall",
        Vec3::new(0., h * 0.5, hz + NEIGHBOR_DEPTH + t * 0.5),
        Vec3::new(w + 2. * t, h, t),
        0.,
    );
    a.box_part(
        Surface::WoodEdge,
        "wall",
        Vec3::new(0., 0.065, hz + NEIGHBOR_DEPTH - 0.014),
        Vec3::new(w, 0.13, 0.024),
        0.002,
    );
    for sign in [-1., 1.] {
        a.box_part(
            Surface::Paint,
            "wall",
            Vec3::new(sign * (hx + t * 0.5), h * 0.5, hz + NEIGHBOR_DEPTH * 0.5),
            Vec3::new(t, h, NEIGHBOR_DEPTH),
            0.,
        );
        a.box_part(
            Surface::WoodEdge,
            "wall",
            Vec3::new(sign * (hx - 0.014), 0.065, hz + NEIGHBOR_DEPTH * 0.5),
            Vec3::new(0.024, 0.13, NEIGHBOR_DEPTH),
            0.002,
        );
    }
}

pub(super) fn glazing(a: &mut Assembly, scene: &IndoorManifest, f: &Facade) {
    let tf = f.side.transform(scene.room_size);
    glazing_at_version(a, tf, f, scene.generator_version);
}

/// Append the production frame, pane and covering assemblies in wall-local coordinates.
pub fn glazing_at(a: &mut Assembly, tf: Transform, f: &Facade) {
    glazing_at_version(
        a,
        tf,
        f,
        crate::scene::procedural_indoor::layout::GENERATOR_VERSION,
    );
}

pub(crate) fn glazing_at_version(a: &mut Assembly, tf: Transform, f: &Facade, version: u32) {
    let operate = version >= super::pane::OPERATING_VERSION
        && a.motion_policy
            .as_ref()
            .is_some_and(|p| p.window_sash_fraction > 0.)
        && f.allows_open_sash();
    let fw = f.frame_width;
    let bar = fw * f.joinery.as_ref().map_or(0.66, |j| j.mullion_fraction);
    let bar_depth = f.frame_depth
        * f.joinery
            .as_ref()
            .map_or(0.88, |j| j.mullion_depth_fraction);
    let frame_label = f.frame_label();
    for o in &f.openings {
        let c = (o.min + o.max) * 0.5;
        let size = o.max - o.min;
        super::reveal::build(a, tf, f, o);
        for x in [o.min.x + fw * 0.5, o.max.x - fw * 0.5] {
            part(
                a,
                tf,
                f.frame,
                &frame_label,
                Vec3::new(x, c.y, -f.recess),
                Vec3::new(fw, size.y, f.frame_depth),
                0.0025,
            );
        }
        for y in [o.min.y + fw * 0.5, o.max.y - fw * 0.5] {
            part(
                a,
                tf,
                f.frame,
                &frame_label,
                Vec3::new(c.x, y, -f.recess),
                Vec3::new(size.x - 2. * fw - 0.002, fw, f.frame_depth),
                0.0025,
            );
        }
        if let Some(j) = &f.joinery {
            let bead = fw * j.face_bead_fraction;
            let z = -f.recess + f.frame_depth * 0.5 + j.face_bead_depth_m * 0.5;
            if bead > 0.001 {
                // Applied bead's back touches the frame; adjacent ends stop
                // beside the jamb. Neither shares a visible coplanar face.
                for x in [o.min.x + fw * 0.5, o.max.x - fw * 0.5] {
                    part(
                        a,
                        tf,
                        f.frame,
                        &frame_label,
                        Vec3::new(x, c.y, z),
                        Vec3::new(bead, size.y - 0.004, j.face_bead_depth_m),
                        0.0005,
                    );
                }
                for y in [o.min.y + fw * 0.5, o.max.y - fw * 0.5] {
                    part(
                        a,
                        tf,
                        f.frame,
                        &frame_label,
                        Vec3::new(c.x, y, z),
                        Vec3::new(size.x - 2. * fw - 0.004, bead, j.face_bead_depth_m),
                        0.0005,
                    );
                }
            }
        }
        let lo = o.min + Vec2::splat(fw);
        let hi = o.max - Vec2::splat(fw);
        let (columns, levels) = f.divisions(o);
        for col in 1..o.columns {
            part(
                a,
                tf,
                f.frame,
                &frame_label,
                Vec3::new(columns[col as usize], c.y, -f.recess),
                Vec3::new(bar, hi.y - lo.y - 0.002, bar_depth),
                0.002,
            );
        }
        for col in 0..o.columns {
            let left = columns[col as usize] + if col == 0 { 0. } else { bar * 0.5 };
            let right =
                columns[col as usize + 1] - if col + 1 == o.columns { 0. } else { bar * 0.5 };
            for &y in &levels[1..levels.len() - 1] {
                part(
                    a,
                    tf,
                    f.frame,
                    &frame_label,
                    Vec3::new((left + right) * 0.5, y, -f.recess),
                    Vec3::new(right - left - 0.002, bar, bar_depth),
                    0.002,
                );
            }
        }
        for (index, pane) in f
            .installations_at(o, &columns, &levels)
            .into_iter()
            .enumerate()
        {
            let motion = if operate {
                super::pane::SashOperation::sample(a, tf, f, o, pane, index)
            } else {
                None
            };
            super::pane::build(a, tf, f, o, pane, motion);
        }

        if o.min.y > 0.25 && f.sill_projection > 0. {
            let (surface, thickness, extension, y) = f.joinery.as_ref().map_or(
                (Surface::WoodEdge, 0.028, 0.015, o.min.y - 0.010),
                |j| {
                    (
                        j.sill_surface,
                        j.sill_thickness_m,
                        j.sill_extension_m,
                        o.min.y - 0.002 - j.sill_thickness_m * 0.5,
                    )
                },
            );
            part(
                a,
                tf,
                surface,
                &frame_label,
                Vec3::new(
                    c.x,
                    y,
                    (f.sill_projection - (f.wall_thickness_m() - 0.006)) * 0.5,
                ),
                Vec3::new(
                    size.x + 2. * extension,
                    thickness,
                    f.wall_thickness_m() - 0.006 + f.sill_projection,
                ),
                0.003,
            );
        }
        if o.operable && o.glazing.is_none() {
            let p = Vec3::new(
                o.max.x - fw * 0.5,
                (o.min.y + 1.1).min(c.y),
                -f.recess + f.frame_depth * 0.5 + 0.013,
            );
            part(
                a,
                tf,
                Surface::Chrome,
                "window",
                p,
                Vec3::new(0.012, 0.095, 0.021),
                0.004,
            );
        }
        if f.treatment.is_some()
            || matches!(
                f.shade,
                Shade::Vertical
                    | Shade::Roman
                    | Shade::Pleated
                    | Shade::Curtain
                    | Shade::PanelTrack
            )
        {
            treatments::build(a, tf, f, o);
            continue;
        }
        if f.shade == Shade::None || f.shade_coverage < 0.02 {
            continue;
        }
        part(
            a,
            tf,
            Surface::Metal,
            "blinds",
            Vec3::new(c.x, o.max.y + 0.005, 0.09),
            Vec3::new(size.x, 0.055, 0.058),
            0.003,
        );
        let height = (size.y - 0.08) * f.shade_coverage;
        if f.shade == Shade::Roller {
            part(
                a,
                tf,
                Surface::FabricAlt,
                "blinds",
                Vec3::new(c.x, o.max.y - 0.04 - height * 0.5, 0.092),
                Vec3::new(size.x - 0.03, height, 0.002),
                0.,
            );
            part(
                a,
                tf,
                Surface::Metal,
                "blinds",
                Vec3::new(c.x, o.max.y - 0.04 - height, 0.092),
                Vec3::new(size.x - 0.025, 0.016, 0.014),
                0.003,
            );
        } else {
            let count = (height / 0.064).floor().clamp(1., 72.) as usize;
            for i in 0..count {
                let p = tf.transform_point(Vec3::new(c.x, o.max.y - 0.07 - i as f32 * 0.064, 0.10));
                a.part(Surface::WoodEdge, "blinds").cuboid(
                    Vec3::new(size.x - 0.025, 0.003, 0.063),
                    0.,
                    Transform::from_translation(p)
                        .with_rotation(tf.rotation * Quat::from_rotation_x(f.shade_tilt)),
                );
            }
        }
    }
}

pub(crate) fn backdrop(a: &mut Assembly, scene: &IndoorManifest) {
    super::super::outdoors::build(a, scene);
}
