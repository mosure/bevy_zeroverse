//! Joined street frontages on a common pedestrian apron. Recessed bays on the
//! street and exposed ends supply parallax without another transmissive layer.
use super::{
    bay::{Aperture, Face},
    *,
};
use crate::scene::procedural_indoor::architecture::outdoors::midground::Terrace;
use rand::Rng;
mod gallery;
mod joint;
mod shopfront;
pub(crate) use gallery::gallery_wing;

struct Stock {
    masonry: Surface,
    wall: String,
    jamb: String,
    door_jamb: String,
    window: String,
    door: String,
    screens: Option<gallery::Screens>,
    front: Option<shopfront::Front>,
}

impl Stock {
    fn sample(seed: u64, masonry: Surface) -> Self {
        Self {
            masonry,
            wall: finish(masonry, "other_structure", seed),
            jamb: finish(Surface::Metal, "window", seed),
            door_jamb: finish(Surface::Metal, "door", seed),
            window: finish(Surface::Glass, "window", seed),
            door: finish(Surface::Paint, "door", seed),
            screens: None,
            front: None,
        }
    }

    fn window(&self, a: &mut Assembly, face: &Face, aperture: &Aperture, recess: f32) {
        aperture.pane(face, a.part(Surface::Glass, &self.window), recess);
        if let Some(screens) = &self.screens {
            screens.lower(a, face, aperture, recess);
        }
    }
}

fn bays(
    a: &mut Assembly,
    face: &Face,
    span: Vec2,
    levels: usize,
    entrance: bool,
    stock: &Stock,
    r: &mut impl Rng,
) {
    let max_cols = (span.x / 1.52).floor().clamp(1., 3.);
    let cols = (span.x / r.random_range(1.4..2.25))
        .round()
        .clamp(1., max_cols) as usize;
    let pitch = span.x / cols as f32;
    let door_col = r.random_range(0..cols);
    let width = (pitch * r.random_range(0.47..0.77)).min(1.61);
    let sill = r.random_range(0.73..1.16);
    let lintel = span.y - r.random_range(0.38..0.69);
    let recess = r.random_range(0.074..0.24);
    let frame = r.random_range(0.032..0.061);
    for level in 0..levels {
        for col in 0..cols {
            let at = Vec2::new(
                (col as f32 + 0.5) * pitch - span.x * 0.5,
                level as f32 * span.y,
            );
            let door = entrance && level == 0 && col == door_col;
            let front = stock.front.as_ref().filter(|_| entrance && level == 0);
            let display = front.and_then(|f| f.display);
            let w = if door {
                front.map_or_else(|| (pitch - 0.22).clamp(0.74, 1.08), |f| f.width)
            } else if display.is_some() {
                width.max(pitch * 0.81)
            } else {
                width
            }
            .min(pitch - 2. * (0.26 + frame));
            let aperture = Aperture {
                lo: at + Vec2::new(-w * 0.5, if door { 0.071 } else { display.unwrap_or(sill) }),
                hi: at
                    + Vec2::new(
                        w * 0.5,
                        if door || display.is_some() {
                            front.map_or(2.17, |f| f.lintel)
                        } else {
                            lintel
                        },
                    ),
            };
            let outer = aperture.expanded(frame);
            let limits = Aperture {
                lo: at - Vec2::X * (pitch * 0.5),
                hi: at + Vec2::new(pitch * 0.5, span.y),
            };
            outer.wall(
                face,
                a.part(stock.masonry, &stock.wall),
                &limits,
                recess + 0.017,
                true,
            );
            aperture.sash(
                face,
                a.part(
                    Surface::Metal,
                    if door { &stock.door_jamb } else { &stock.jamb },
                ),
                &outer,
                recess - 0.014,
                0.014,
            );
            if door {
                if let Some(front) = front {
                    front.entrance(a, face, &aperture, recess, stock, span.x);
                } else {
                    aperture.pane(face, a.part(Surface::Paint, &stock.door), recess);
                }
            } else {
                stock.window(a, face, &aperture, recess);
            }
        }
    }
}

/// Use the same tenancy treatment on the edge of the block. Pull the
/// awning back from radial party walls and clear the curb at its tip.
pub(super) fn shop(
    a: &mut Assembly,
    face: &Face,
    seed: u64,
    masonry: Surface,
    span: Vec2,
    paving: f32,
    tangent: f32,
) {
    let mut stock = Stock::sample(seed, masonry);
    let mut front = shopfront::Front::for_lot(seed, seed, 0, span.y, span.x, paving);
    front.keep_inside(tangent);
    stock.front = Some(front);
    bays(
        a,
        face,
        span,
        1,
        true,
        &stock,
        &mut stream(seed, u64::from_le_bytes(*b"SkyStore")),
    );
}

pub(in super::super) fn build(a: &mut Assembly, row: &Terrace, version: u32) {
    let apron = crate::scene::procedural_indoor::architecture::outdoors::ground::paving_label(
        version,
        Surface::Concrete,
        "floor",
        row.finish_seed,
    );
    let mut r = stream(row.seed, 0x5445_5252_4143_4553);
    let axis = row.axis().extend(0.).xzy();
    let normal = row.front.extend(0.).xzy();
    // Exterior grade is -0.070 m. Bury the foundation bottom so that neither
    // the render mesh nor the annotation intersection sees coincident planes.
    let outer_front = row.center.extend(-0.075).xzy() + normal * row.size.y * 0.5;
    let count = (row.size.x / r.random_range(2.65..4.30))
        .round()
        .clamp(1., 4.) as usize;
    let weights: Vec<f32> = (0..count).map(|_| r.random_range(0.82..1.18)).collect();
    let total: f32 = weights.iter().sum();
    let masonry = [Surface::Paint, Surface::Concrete, Surface::Terracotta][r.random_range(0..3)];
    let pitch = r.random_range(2.76_f32..3.35).min(row.eaves_limit - 0.22);
    let max_levels = ((row.eaves_limit - 0.16) / pitch).floor().clamp(1., 3.) as usize;
    let typical = r.random_range(1..=max_levels);
    let mut left = -row.size.x * 0.5;
    let mut previous = None;
    for (idx, w) in weights.into_iter().enumerate() {
        let plot = row.size.x * w / total;
        let width = plot - joint::GAP;
        let setback = r.random_range(0.06..0.29);
        let depth = row.size.y - setback;
        let x = left + plot * 0.5;
        left += plot;
        let levels = if r.random_bool(0.38) {
            r.random_range(1..=max_levels)
        } else {
            typical
        };
        let height = levels as f32 * pitch;
        let fascia = r.random_range(0.07_f32..0.15);
        let front_h = height + fascia;
        let back_h = front_h + r.random_range(0.0_f32..0.72).min(row.eaves_limit - front_h);
        let mut stock = Stock::sample(
            if idx == 0 || r.random_bool(0.65) {
                row.finish_seed
            } else {
                row.seed
            },
            masonry,
        );
        if version >= crate::scene::procedural_indoor::envelope::courtyard::OPEN_EDGE_VERSION {
            let end = joint::End {
                setback,
                front_h,
                back_h,
            };
            if let Some(neighbor) = previous {
                let seam = Face {
                    stitched: version >= elevation::VERSION,
                    origin: outer_front + axis * (x - plot * 0.5),
                    axis,
                    normal,
                };
                end.close(a, &seam, neighbor, row.size.y);
            }
            previous = Some(end);
            stock.front = Some(shopfront::Front::sample(
                row,
                idx,
                pitch,
                width,
                row.apron + setback,
            ));
            stock.screens = gallery::Screens::sample(row.seed);
        }
        let face = Face {
            stitched: version >= elevation::VERSION,
            origin: outer_front + axis * x - normal * setback,
            axis,
            normal,
        };
        bays(
            a,
            &face,
            Vec2::new(width, pitch),
            levels,
            true,
            &stock,
            &mut r,
        );
        let half = width * 0.5;
        face.panel(
            a.part(masonry, &stock.wall),
            Vec2::new(-half, height),
            Vec2::new(half, front_h),
            0.,
        );
        let rear = Face {
            stitched: version >= elevation::VERSION,
            origin: face.origin - normal * depth,
            axis: -axis,
            normal: -normal,
        };
        rear.panel(
            a.part(masonry, &stock.wall),
            Vec2::new(-half, 0.),
            Vec2::new(half, back_h),
            0.,
        );
        let point = |x, y, z| face.point(Vec2::new(x, y), z);
        for (sign, exposed) in [(-1., idx == 0), (1., idx + 1 == count)] {
            let x = sign * half;
            let side = Face {
                stitched: version >= elevation::VERSION,
                origin: point(x, 0., depth * 0.5),
                axis: -normal,
                normal: axis * sign,
            };
            if exposed {
                bays(
                    a,
                    &side,
                    Vec2::new(depth, pitch),
                    levels,
                    false,
                    &stock,
                    &mut r,
                );
            }
            let foot = if exposed { height } else { 0. };
            a.part(masonry, &stock.wall).metric_quad(
                [
                    point(x, foot, 0.),
                    point(x, foot, depth),
                    point(x, back_h, depth),
                    point(x, front_h, 0.),
                ],
                axis * sign,
            );
        }
        a.part(Surface::Metal, "other_structure").metric_quad(
            [
                point(-half, front_h, 0.),
                point(half, front_h, 0.),
                point(half, back_h, depth),
                point(-half, back_h, depth),
            ],
            Vec3::Y,
        );
        a.part(masonry, &stock.wall).metric_quad(
            [
                point(-half, 0., 0.),
                point(half, 0., 0.),
                point(half, 0., depth),
                point(-half, 0., depth),
            ],
            Vec3::NEG_Y,
        );
        // Each sidewalk panel reaches its own threshold. The slab bottom is
        // buried in grade and the expansion joint separates adjacent panels.
        face.block(
            a.part(Surface::Concrete, &apron),
            Vec3::new(0., 0.032, -(row.apron + setback) * 0.5),
            Vec3::new(plot - 0.009, 0.070, row.apron + setback),
        );
    }
}
