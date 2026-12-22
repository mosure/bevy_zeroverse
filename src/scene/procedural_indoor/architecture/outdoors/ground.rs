//! Landscaped grade outside the primary room. The near field follows permanent
//! window apertures; each courtyard's soil opening follows its installed trees.
use super::super::super::materials::exterior::{
    ground::{Cover, VERSION},
    label,
};
use super::*;
use crate::scene::procedural_indoor::{
    envelope::courtyard::OPEN_EDGE_VERSION, footprint::Footprint,
};
mod paving;
pub(super) mod planting_bed;
mod skin;
pub(super) use paving::Frame;
use paving::{Paving, Rect};

pub(super) const FIRST_VERSION: u32 = 173;
pub(super) const GRADE: f32 = -0.07;
pub(super) const PATIO: f32 = 0.03;

#[derive(Clone, Copy)]
struct Forecourt {
    rect: Rect,
    paving: Paving,
    seed: u64,
}

fn surrounds(
    scene: &IndoorManifest,
    windows: &[WindowView],
    d: &District,
    mut visit: impl FnMut(Rect, Option<Forecourt>),
) {
    let half = scene.room_size.xz() * 0.5;
    let (left, right, back, front) = (
        -half.x - 0.5,
        half.x + 0.5,
        -half.y - 0.5,
        half.y + scene.adjoining_space().max_depth() + 0.5,
    );
    // Land use is shared around the property. Independent per-side opt-outs
    // otherwise put paving on almost every multi-frontage site.
    let hardscape = scene.generator_version >= FIRST_VERSION
        && stream(scene.seed, 9538).random::<f32>() >= 0.08 + 0.16 * (1. - d.building_fraction);
    // The sky closes on a sphere, measured from the lot centre. Adding
    // 18 m independently to each short wall can end the ground several
    // metres before that sphere. This exposes sky below grade behind
    // parapets and through glazing on the short dimension of long rooms.
    let far = if scene.generator_version >= OPEN_EDGE_VERSION {
        super::super::background::radius(scene) + 0.10
    } else {
        0.
    };
    let out_left = (left - 18.).min(-far);
    let out_right = (right + 18.).max(far);
    let out_back = (back - 18.).min(-far);
    let out_front = (front + 18.).max(far);
    let bounds = [
        (
            Vec2::new(out_left, out_back),
            Vec2::new(left, out_front),
            Vec2::NEG_X,
        ),
        (
            Vec2::new(right, out_back),
            Vec2::new(out_right, out_front),
            Vec2::X,
        ),
        (
            Vec2::new(left, out_back),
            Vec2::new(right, back),
            Vec2::NEG_Y,
        ),
        (Vec2::new(left, front), Vec2::new(right, out_front), Vec2::Y),
    ];
    for (side, (lo, hi, outward)) in bounds.into_iter().enumerate() {
        let bounds = Rect { lo, hi };
        let field = hardscape
            .then(|| {
                let mut r = stream(scene.seed, 9541 + side as u64);
                // Weighted reservoir favours wider, lower openings. An installation
                // can also occur outside a narrow clerestory; camera count is irrelevant.
                let mut choice = None;
                let mut sum = 0.;
                for w in windows {
                    let alignment = w.normal.dot(outward);
                    if alignment < 0.58 {
                        continue;
                    }
                    let weight = (alignment * w.width / (0.45 + w.sill.max(0.))).max(0.001);
                    sum += weight;
                    if r.random::<f32>() * sum < weight {
                        choice = Some(w);
                    }
                }
                let w = choice?;
                // Some open gardens deliberately keep uninterrupted soft ground.
                if r.random_bool(0.14) {
                    return None;
                }
                let normal = outward.abs();
                let tangent = normal.yx();
                let span = (w.width * r.random_range(1.1..2.6) + r.random_range(3.0..8.0))
                    .min(bounds.size().dot(tangent) - 0.20);
                let depth = r.random_range(3.1..8.7);
                let along = (w.center.dot(tangent) + r.random_range(-0.22..0.22) * span).clamp(
                    lo.dot(tangent) + span * 0.5 + 0.06,
                    hi.dot(tangent) - span * 0.5 - 0.06,
                );
                let lip = lo.dot(outward).min(hi.dot(outward))
                    + d.paving_width
                    + r.random_range(0.07..0.30);
                let c = tangent * along + outward * (lip + depth * 0.5);
                let extent = (tangent * span + normal * depth) * 0.5;
                let rect = Rect {
                    lo: c - extent,
                    hi: c + extent,
                };
                let seed = r.random();
                Some(Forecourt {
                    rect,
                    seed,
                    paving: Paving::sample(seed, rect),
                })
            })
            .flatten();
        visit(bounds, field);
    }
    for (mut lo, mut hi) in scene.adjoining_space().recesses(scene.room_size) {
        if lo.x < -half.x + 0.01 {
            lo.x = left;
        } else {
            hi.x = right;
        }
        hi.y = front;
        visit(Rect { lo, hi }, None);
    }
}

pub(super) fn forecourts(
    scene: &IndoorManifest,
    windows: &[WindowView],
    district: &District,
) -> Vec<Footprint> {
    let mut reserved = Vec::new();
    surrounds(scene, windows, district, |_, apron| {
        if let Some(Forecourt { rect, .. }) = apron {
            reserved.push(Footprint::oriented(
                (rect.lo + rect.hi) * 0.5,
                rect.size(),
                0.,
            ));
        }
    });
    reserved
}

pub(super) fn grade(
    a: &mut Assembly,
    scene: &IndoorManifest,
    windows: &[WindowView],
    d: &District,
) -> Vec<[Vec3; 2]> {
    let mut foundation = Vec::new();
    let (surface, ground_label) = if scene.generator_version >= VERSION {
        let cover = Cover::site(scene.seed, d.building_fraction);
        (cover.surface(), cover.label("floor"))
    } else {
        let surface = if stream(scene.seed, 6389).random_bool(0.45) {
            Surface::Soil
        } else {
            Surface::Concrete
        };
        (surface, label(surface, "floor", scene.seed))
    };
    let frame = Frame::new(Vec2::ZERO, 0.);
    let mut plots = Vec::with_capacity(6);
    surrounds(scene, windows, d, |r, court| plots.push((r, court)));
    if scene.generator_version >= OPEN_EDGE_VERSION {
        let raised = d.elevation.storeys != 0;
        skin::append(
            a.part(surface, &ground_label),
            &plots,
            raised.then_some(&mut foundation),
        );
    }
    for (r, court) in plots {
        if scene.generator_version < OPEN_EDGE_VERSION {
            let g = a.part(surface, &ground_label);
            let first = g.positions.len();
            if let Some(c) = court {
                paving::fill_apron(frame, g, r, c.rect, GRADE, c.paving.relief);
            } else {
                g.cuboid(
                    Vec3::new(r.size().x, 0.20, r.size().y),
                    0.,
                    Transform::from_xyz((r.lo.x + r.hi.x) * 0.5, -0.17, (r.lo.y + r.hi.y) * 0.5),
                );
            }
            if scene.generator_version >= VERSION {
                // A continuous site-space chart across corners, recesses and cutbacks.
                for i in first..g.positions.len() {
                    if g.normals[i][1] > 0.99 {
                        let [x, _, z] = g.positions[i];
                        g.uvs[i] = [x, -z];
                    }
                }
            }
        }
        if let Some(c) = court {
            c.paving.lay(
                frame,
                a.part(
                    c.paving.surface,
                    &paving_label(scene.generator_version, c.paving.surface, "floor", c.seed),
                ),
                c.rect,
                GRADE,
                None,
            );
        }
    }
    foundation
}

pub(super) fn paving_label(version: u32, surface: Surface, name: &str, seed: u64) -> String {
    if version >= VERSION {
        Cover::paving(seed, surface).label(name)
    } else {
        label(surface, name, seed)
    }
}

#[derive(Clone, Copy)]
struct Bed {
    outer: Rect,
    soil: Rect,
    elevation: f32,
    coping: f32,
}

impl Bed {
    fn bounds(self) -> bevy::math::Rect {
        bevy::math::Rect::from_corners(self.outer.lo, self.outer.hi)
    }

    fn fit(p: &Parcel, frame: Frame, plants: &[IndoorObject], version: u32) -> Option<Self> {
        if p.kind != 2 || plants.is_empty() {
            return None;
        }
        let mut r = stream(p.seed, 9557);
        let mut lo = Vec2::splat(f32::INFINITY);
        let mut hi = -lo;
        for plant in plants {
            let center = frame.local(plant.position.xz());
            let flank = (plant.size.x * 0.24).clamp(0.26, 0.82);
            let spread = Vec2::new(
                flank * r.random_range(1.0..1.7),
                flank * r.random_range(1.05..1.9),
            );
            lo = lo.min(center - spread);
            hi = hi.max(center + spread);
        }
        let half = p.size * 0.5;
        let soil = Rect {
            lo: lo.max(-half + 0.12),
            hi: hi.min(if version >= plants::LANDSCAPE_VERSION {
                half - 0.12
            } else {
                Vec2::new(half.x - 0.12, p.size.y * 0.18)
            }),
        };
        Some(Self {
            outer: soil.inset(-r.random_range(0.038..0.082)),
            soil,
            elevation: PATIO - r.random_range(0.045..0.088),
            coping: PATIO + r.random_range(0.009..0.024),
        })
    }
}

/// The same coping footprint is used to place a new planting strip
/// beside a dining group and to cut the actual opening in its paving.
pub(super) fn patio_bed(
    p: &Parcel,
    plants: &[IndoorObject],
    version: u32,
) -> Option<bevy::math::Rect> {
    Bed::fit(p, Frame::new(p.center, p.yaw), plants, version).map(Bed::bounds)
}

/// Raised planters share the coping topology used by recessed soil beds.
/// The root plane stops at the inside of the return on all four sides.
pub(super) fn trough(
    a: &mut Assembly,
    tf: Transform,
    size: Vec3,
    stock: Surface,
    seed: u64,
    nursery: plants::bed::Collection,
) {
    let d = size.xz() * 0.5;
    let outer = Rect { lo: -d, hi: d };
    let inner = outer.inset(match stock {
        Surface::Metal => 0.024,
        Surface::WoodEdge => 0.036,
        _ => 0.052,
    });
    let frame = Frame::oriented(tf.translation.xz(), tf.rotation);
    let top = tf.translation.y + size.y;
    let soil = top - 0.023;
    let (cap, thickness, inset) = match stock {
        Surface::Metal => (stock, 0.032, 0.013),
        Surface::WoodEdge => (Surface::Metal, 0.043, 0.021),
        Surface::Terracotta => (stock, 0.059, 0.026),
        _ => (Surface::Concrete, 0.071, 0.030),
    };
    frame.skirt(
        a.part(stock, &label(stock, "plant", seed)),
        outer,
        tf.translation.y - 0.009,
        top - thickness,
        inset,
    );
    frame.rim(
        a.part(cap, &label(cap, "plant", seed)),
        outer,
        inner,
        soil,
        top - thickness,
        top,
    );
    frame.top(a.part(Surface::Soil, "plant"), inner, soil, Vec2::ZERO);
    let soil_frame =
        Transform::from_translation(tf.translation.with_y(soil)).with_rotation(tf.rotation);
    plants::bed::plant_trough(a, nursery, seed, soil_frame, inner.size());
}

/// Raised courtyard / pergola deck. Paver joints and the tree opening both have
/// real returns, so surface normals, depth and RGB agree at their edges.
pub(super) fn patio(
    a: &mut Assembly,
    p: &Parcel,
    plants: &mut [IndoorObject],
    version: u32,
) -> Option<bevy::math::Rect> {
    let frame = Frame::new(p.center, p.yaw);
    let rect = Rect {
        lo: -p.size * 0.5,
        hi: p.size * 0.5,
    };
    let program = Paving::sample(p.seed, rect);
    let bed = Bed::fit(p, frame, plants, version);
    let substrate = a.part(
        Surface::Concrete,
        &paving_label(version, Surface::Concrete, "floor", p.seed),
    );
    frame.base(
        substrate,
        rect,
        -0.08,
        PATIO - program.relief,
        bed.map(|b| b.outer),
    );
    program.lay(
        frame,
        a.part(
            program.surface,
            &paving_label(version, program.surface, "floor", p.seed),
        ),
        rect,
        PATIO,
        bed.map(|b| b.outer.inset(-program.joint * 0.5)),
    );
    if let Some(b) = bed {
        let border = a.part(
            Surface::Concrete,
            &paving_label(version, Surface::Concrete, "floor", p.seed),
        );
        frame.rim(
            border,
            b.outer,
            b.soil,
            b.elevation,
            PATIO - program.relief,
            b.coping,
        );
        let soil = if version >= VERSION {
            Cover::Earth.label("floor")
        } else {
            label(Surface::Soil, "floor", p.seed)
        };
        frame.top(
            a.part(Surface::Soil, &soil),
            b.soil,
            b.elevation,
            Vec2::ZERO,
        );
        for plant in plants {
            plant.position.y = b.elevation;
        }
    }
    bed.map(Bed::bounds)
}

pub(super) fn measure(
    scene: &IndoorManifest,
    windows: &[WindowView],
    district: &District,
    sites: &[Parcel],
    entrances: &mut Vec<(usize, streets::Entrance)>,
    out: &mut Vec<(&'static str, f32)>,
) {
    if scene.generator_version < FIRST_VERSION {
        return;
    }
    if scene.generator_version >= VERSION {
        out.push((
            "exterior_grade_cover",
            Cover::site(scene.seed, district.building_fraction) as u32 as f32,
        ));
    }
    let mut courts = 0;
    surrounds(scene, windows, district, |_, c| {
        if let Some(c) = c {
            courts += 1;
            out.push((
                "exterior_forecourt_area_m2",
                c.rect.size().element_product(),
            ));
            out.push(("exterior_forecourt_slabs", c.paving.panel_count() as f32));
            out.push(("exterior_forecourt_bond", c.paving.bond as u32 as f32));
            paving_metrics(c.paving, c.rect, out);
        }
    });
    out.push(("exterior_forecourts", courts as f32));
    let tree_sites = trees::sites(scene, sites);
    let mut tree_count = 0;
    for (i, p) in sites.iter().enumerate() {
        if p.kind == 1 && scene.generator_version >= plants::LANDSCAPE_VERSION {
            let (plants, tree) = garden_stock(scene, p, tree_sites.contains(&i));
            planting::measure(p, &plants, tree.as_ref(), out);
            if let Some(tree) = tree {
                tree.measure(out);
                tree_count += 1;
            }
        }
        if !matches!(p.kind, 2 | 3) {
            continue;
        }
        let p = &seating::patio_frame(p, scene.generator_version);
        let rect = Rect {
            lo: -p.size * 0.5,
            hi: p.size * 0.5,
        };
        paving_metrics(Paving::sample(p.seed, rect), rect, out);
        if p.kind != 2 {
            continue;
        }
        if let Some(dining) = patio::Dining::fit(p, scene.generator_version) {
            if scene.generator_version
                >= crate::scene::procedural_indoor::envelope::courtyard::LANDSCAPED_COURT_VERSION
            {
                out.push(("exterior_patio_specimen_trees", 0.));
            }
            if scene.generator_version
                >= crate::scene::procedural_indoor::envelope::courtyard::OPEN_EDGE_VERSION
            {
                entrances.push((i, dining.approach(p)));
                let border = dining.border(p, scene);
                let edge = patio::Divider::fit(p, &dining, &border, scene.generator_version);
                patio::Divider::measure(edge.as_ref(), out);
                out.push(("exterior_patio_dining_plants", border.len() as f32));
                for plant in border {
                    out.push(("exterior_rooted_plant_height_m", plant.size.y));
                    out.push(("exterior_rooted_plant_species", plant.variant as f32));
                }
            }
            dining.measure(out);
            dining.service(p, scene).measure(out);
            continue;
        }
        if scene.generator_version
            >= crate::scene::procedural_indoor::envelope::courtyard::TERRACE_VERSION
        {
            out.push(("exterior_patio_dining_tables", 0.));
            out.push(("exterior_patio_cafe_seats", 0.));
            out.push(("exterior_patio_parasols", 0.));
        }
        let (plants, tree) = garden_stock(scene, p, tree_sites.contains(&i));
        if scene.generator_version
            >= crate::scene::procedural_indoor::envelope::courtyard::LANDSCAPED_COURT_VERSION
        {
            out.push((
                "exterior_patio_specimen_trees",
                u8::from(tree.is_some()) as f32,
            ));
        }
        if let Some(t) = tree {
            t.measure(out);
            tree_count += 1;
        }
        if scene.generator_version >= plants::LANDSCAPE_VERSION {
            planting::measure(p, &plants, tree.as_ref(), out);
        }
        let bed = Bed::fit(
            p,
            Frame::new(p.center, p.yaw),
            &plants,
            scene.generator_version,
        );
        if scene.generator_version >= seating::FIRST_VERSION {
            let seats = seating::plan(p, bed.map(Bed::bounds), &plants);
            out.push((
                "exterior_courtyard_benches",
                seats.iter().flatten().count() as f32,
            ));
            for seat in seats.iter().flatten() {
                seat.measure(out);
            }
        }
        if let Some(b) = bed {
            out.push((
                "exterior_courtyard_soil_area_m2",
                b.soil.size().element_product(),
            ));
            out.push(("exterior_courtyard_soil_recess_m", PATIO - b.elevation));
        }
    }
    if scene.generator_version >= trees::VERSION {
        out.push(("exterior_landscape_trees", tree_count as f32));
    }
}
fn paving_metrics(p: Paving, rect: Rect, out: &mut Vec<(&'static str, f32)>) {
    let module = p.module(rect);
    out.extend([
        ("exterior_paving_joint_width_m", p.joint),
        ("exterior_paving_stock_length_m", module.x),
        ("exterior_paving_course_width_m", module.y),
        (
            "exterior_paving_fired_clay",
            f32::from(p.surface == Surface::Terracotta),
        ),
    ]);
}

#[cfg(test)]
mod tests;
