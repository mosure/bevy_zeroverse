//! A single wall-scale commission on the actual plaster face. The print
//! occupies a free slot in the room's normal art atlas. No decal geometry,
//! extra collision surface or change to the wall's semantic class.
use super::{editions, parameters_at, sheets, stream, variants, IndoorManifest, Surface};
use crate::scene::procedural_indoor::{
    envelope::polygon,
    layout::{AdjoiningPanels, ObjectKind},
};
use bevy::prelude::{Transform, Vec3};
use rand::Rng;

#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub(crate) struct Mural {
    pub edge: usize,
    pub slot: usize,
    pub width: f32,
    pub bottom: f32,
    pub top: f32,
}

// The same plaster atlas covers every wall. Reserve the longest spans
// for large shapes with no fine lines or small subjects to blur away.
const PANORAMA_WIDTH_M: f32 = 15.8;

impl Mural {
    pub(crate) fn aspect(&self) -> f32 {
        self.width / (self.top - self.bottom)
    }

    pub(crate) fn sample(scene: &IndoorManifest) -> Option<Self> {
        if scene.generator_version < editions::VERSION || scene.program.is_none() {
            return None;
        }
        let env = scene.envelope.as_ref()?;
        let seed = scene.material_seed();
        let mut r = stream(seed, u64::from_le_bytes(*b"Frescoes"));
        if !r.random_bool(0.24) {
            return None;
        }
        let mut draw = Commission::default();
        // Pick by exposed area, irrespective of room name. Account for the
        // actual cutouts, cladding and large pieces already on the wall.
        for wall in &env.walls {
            if wall.open_frontage.is_some() {
                continue;
            }
            let edge = wall.edge;
            let a = env.footprint[edge];
            let b = env.footprint[(edge + 1) % env.footprint.len()];
            let width = a.distance(b);
            let left = env.ceiling_height(scene.room_size, a);
            let right = env.ceiling_height(scene.room_size, b);
            let bottom = wall.lining.map_or(0., |l| l.installed_height(left, right));
            let cutouts = wall
                .aperture_bounds()
                .map(|(lo, hi)| (hi.x - lo.x) * (hi.y - bottom.max(lo.y)).max(0.))
                .sum::<f32>();
            draw.consider(
                scene,
                &mut r,
                WallField {
                    edge,
                    width,
                    left,
                    right,
                    bottom,
                    cutouts,
                    tf: env.wall_transform(edge),
                    neighbor: false,
                },
            );
        }
        draw.candidate?.assign(scene, &mut r)
    }

    /// One free plate at most. A commission on the main walls always has
    /// priority. The far room gets an independent chance on remaining plaster.
    pub(crate) fn placements(scene: &IndoorManifest) -> [Option<Self>; 2] {
        let main = Self::sample(scene);
        let adjoining = if main.is_none() {
            Self::adjoining(scene)
        } else {
            None
        };
        [main, adjoining]
    }

    fn adjoining(scene: &IndoorManifest) -> Option<Self> {
        if scene.generator_version < AdjoiningPanels::VERSION || scene.program.is_none() {
            return None;
        }
        let elevation = scene.adjoining_elevation.as_ref()?;
        let mut r = stream(scene.material_seed(), u64::from_le_bytes(*b"BayPaint"));
        if !r.random_bool(0.22) {
            return None;
        }
        let outline = scene.adjoining_space().footprint(scene.room_size);
        let panels = AdjoiningPanels::sample(scene, &outline);
        let mut draw = Commission::default();
        for (edge, (p, q)) in polygon::edges(&outline).enumerate().skip(1) {
            // Leave the window wall for glazing and joinery. Edge zero is
            // the shared entrance and has no independent inside face.
            let width = p.distance(q);
            if width >= PANORAMA_WIDTH_M
                || elevation.windows.as_ref().is_some_and(|w| w.edge == edge)
            {
                continue;
            }
            let left = scene.ceiling_height(p);
            let right = scene.ceiling_height(q);
            let bottom = panels
                .and_then(|s| s.at(edge, &outline))
                .map_or(0., |s| s.installed_height(left, right));
            draw.consider(
                scene,
                &mut r,
                WallField {
                    edge,
                    width,
                    left,
                    right,
                    bottom,
                    cutouts: 0.,
                    tf: polygon::wall_frame(p, q),
                    neighbor: true,
                },
            );
        }
        draw.candidate?.assign(scene, &mut r)
    }

    fn assign(self, scene: &IndoorManifest, r: &mut impl Rng) -> Option<Self> {
        let mut m = self;
        let seed = scene.material_seed();
        let mut plates = sheets::occupied(scene);
        // Restrict oversized prints to matte stocks and continuous subjects
        // which can carry an interruption from a door or window. Do not
        // reassign a picture or block a room if the remaining stock is full.
        for _ in 0..16 {
            let slot = plates.next(r.random_range(0..variants::CONTENT_COUNT))?;
            let plate = variants::content_seed(seed, Surface::Art, slot);
            let p = parameters_at(plate, scene.generator_version);
            if p.finish.varnish == 0.
                && continuous(p.subject)
                && (m.width < PANORAMA_WIDTH_M || matches!(p.subject, 24 | 25))
            {
                m.slot = slot;
                return Some(m);
            }
        }
        None
    }
}

struct WallField {
    edge: usize,
    width: f32,
    left: f32,
    right: f32,
    bottom: f32,
    cutouts: f32,
    tf: Transform,
    neighbor: bool,
}

#[derive(Default)]
struct Commission {
    weight: f32,
    candidate: Option<Mural>,
}

impl Commission {
    fn consider(&mut self, scene: &IndoorManifest, r: &mut impl Rng, field: WallField) {
        let WallField {
            edge,
            width,
            left,
            right,
            bottom,
            cutouts,
            tf,
            neighbor,
        } = field;
        let top = left.max(right);
        let height = top - bottom;
        let expansive = width >= PANORAMA_WIDTH_M;
        let max_aspect = if expansive { 7. } else { 4.65 };
        if !(2.45..40.).contains(&width)
            || height < if expansive { 2.8 } else { 1.74 }
            || !(0.81..max_aspect).contains(&(width / height))
        {
            return;
        }
        let area = width * height;
        let blank = width * ((left + right) * 0.5 - bottom) - cutouts;
        if blank < area * 0.63 || blank < 5.4 {
            return;
        }
        let free = blank - covered(scene, tf, width, bottom, top, neighbor);
        if free < area * 0.6 || free < 5.1 {
            return;
        }
        // Prefer an unbroken wall over a longer but busier one.
        let score = free.min(40.) * (free / area).powi(3);
        self.weight += score;
        if r.random_range(0.0..self.weight) < score {
            self.candidate = Some(Mural {
                edge,
                slot: 0,
                width,
                bottom,
                top,
            });
        }
    }
}

fn continuous(subject: u32) -> bool {
    matches!(subject,14..=16|18..=20|22..=25)
}

fn covered(
    scene: &IndoorManifest,
    tf: Transform,
    width: f32,
    bottom: f32,
    top: f32,
    neighbor: bool,
) -> f32 {
    let mut used = 0.;
    let across = tf.rotation * Vec3::X;
    let inside = tf.rotation * Vec3::Z;
    for o in scene
        .objects
        .iter()
        .filter(|o| o.neighbor == neighbor && o.position.y + o.size.y > bottom)
    {
        use ObjectKind::*;
        let d = o.position - tf.translation;
        let z = d.dot(inside);
        if !(-0.04..=0.84).contains(&z) {
            continue;
        }
        let (sin, cos) = o.yaw.sin_cos();
        let facing = inside.dot(Vec3::new(sin, 0., cos)).abs();
        if facing < 0.94 {
            continue;
        }
        let x = d.dot(across);
        let span = (x + 0.5 * o.size.x).min(width * 0.5) - (x - 0.5 * o.size.x).max(-width * 0.5);
        let high = (d.y + o.size.y).min(top) - d.y.max(bottom);
        if span <= 0. || high <= 0. {
            continue;
        }
        match o.kind {
            // A framed picture or small hanging over a continuous mural
            // reads as a misplaced decal, even at postcard scale.
            WallArt if o.support.is_none() && z < 0.44 => return f32::INFINITY,
            WallArt | Whiteboard | ProjectionScreen | Display | NoticeBoard | PlantingBed
                if z < 0.44 =>
            {
                // Keep a clear background for other focal pieces.
                if span * high > 0.57 {
                    return f32::INFINITY;
                }
                used += span * high * 2.;
            }
            _ if o.support.is_none() => used += span * high,
            _ => {}
        }
    }
    used
}

/// A room-scale wall needs finer line work than a framed print. Spend the
/// texels on the coloured drawing. The underlying satin-matte plaster has
/// no woven canvas relief and its smooth grain needs only a small map.
pub(in super::super) fn maps(seed: u64, version: u32, aspect: f32) -> [super::Image; 3] {
    use super::super::{field, filter, mip_image, ImageSampler, MapType};
    let mut p = parameters_at(seed, version);
    debug_assert!(p.finish.varnish == 0.);
    let mut r = stream(seed, u64::from_le_bytes(*b"Limewash"));
    let white: [f32; 3] = [239., 236., 227.];
    let wash: f32 = r.random_range(0.082..0.29);
    for ink in &mut p.composition.palette {
        for (component, paper) in ink.iter_mut().zip(white) {
            let v = f32::from(*component);
            *component = (v + (paper - v) * wash).round() as u8;
        }
    }
    let paint = editions::wall(&p, aspect);
    let color = mip_image(paint, 512, MapType::Color);
    const SIDE: usize = 128;
    let grain = field::PreparedPeriodic::new([57, 53], seed ^ 2536693, &mut 4096);
    let field = grain.raster::<SIDE>();
    let mut normal = Vec::with_capacity(SIDE * SIDE * 4);
    let mut roughness = Vec::with_capacity(SIDE * SIDE * 4);
    let relief = r.random_range(0.031..0.098);
    let base = p.finish.roughness.max(0.72);
    let mut previous = field.row(SIDE - 1);
    for y in 0..SIDE {
        let row = field.row(y);
        for x in 0..SIDE {
            let v = row[x];
            let dx = (row[(x + SIDE - 1) % SIDE] - v) * relief;
            let dy = (previous[x] - v) * relief;
            normal.extend(filter::encode(Vec3::new(dx, dy, 1.).normalize()));
            let matte = base + (v - 0.5) * 0.08;
            roughness.extend([255, (255. * matte).round() as u8, 0, 255]);
        }
        previous = row;
    }
    let [normal, orm] = filter::relief_images(normal, roughness, SIDE as u32);
    [color, normal, orm].map(|mut image| {
        image.sampler = ImageSampler::linear();
        image
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::{
        layout::{IndoorLayout, IndoorManifest},
        objects::audit,
    };
    #[test]
    fn a_mural_leaves_a_framed_installation_alone_even_if_it_is_small() {
        let mut room =
            IndoorManifest::generate_with_humans(317282, IndoorLayout::Mixed, 0.65, 0, 0.45)
                .unwrap();
        let m = Mural::sample(&room).unwrap();
        let tf = room.envelope.as_ref().unwrap().wall_transform(m.edge);
        let mut picture = audit::fixture(ObjectKind::WallArt, 0);
        picture.size = Vec3::new(0.27, 0.3, 0.03);
        picture.position = tf.transform_point(Vec3::new(0., m.bottom + 0.4, 0.02));
        picture.yaw = tf.rotation.to_euler(bevy::math::EulerRot::YXZ).0;
        picture.id = room.objects.len();
        room.objects.push(picture);
        assert!(Mural::sample(&room).is_none_or(|work| work.edge != m.edge));
    }

    #[test]
    fn broad_friezes_reach_long_spans_including_sports_halls() {
        let mut subjects = std::collections::BTreeSet::new();
        let mut walls = 0;
        for seed in 8200..8328 {
            let room =
                IndoorManifest::generate_with_humans(seed, IndoorLayout::Gymnasium, 0.65, 0, 0.45)
                    .unwrap();
            let Some(m) = Mural::sample(&room) else {
                continue;
            };
            if m.width < PANORAMA_WIDTH_M {
                continue;
            }
            assert_eq!(Mural::sample(&room), Some(m));
            assert!(m.top - m.bottom >= 2.8 && m.aspect() < 7.);
            let plate = variants::content_seed(room.material_seed(), Surface::Art, m.slot);
            let p = parameters_at(plate, room.generator_version);
            assert_eq!(p.finish.varnish, 0.);
            subjects.insert(p.subject);
            walls += 1;
        }
        assert_eq!(subjects, [24, 25].into_iter().collect());
        assert!((3..=48).contains(&walls), "{walls} of 128 halls");
    }

    #[test]
    fn mural_uses_high_resolution_pigment_and_a_matte_mineral_surface() {
        let version = editions::VERSION;
        let mut seen = std::collections::BTreeSet::new();
        for seed in 0..1024 {
            let program = parameters_at(seed, version);
            if program.finish.varnish != 0.
                || !continuous(program.subject)
                || !seen.insert(program.subject)
            {
                continue;
            }
            let [ink, relief, finish] = maps(seed, version, 3.4);
            assert_eq!(ink.texture_descriptor.mip_level_count, 10);
            assert_eq!(ink.width(), 512);
            let pixels = &ink.data.unwrap()[..512 * 512 * 4];
            let texels = pixels.as_chunks::<4>().0;
            assert!(texels.iter().all(|v| v[3] == 255));
            // Nonconstant two-by-two cells prove this is a new chart of
            // vector paths, rather than a doubled 256-square bitmap.
            assert!(
                (0..512)
                    .step_by(2)
                    .map(|y| {
                        let i = y * 512;
                        (0..512)
                            .step_by(2)
                            .filter(|&x| {
                                texels[i + x] != texels[i + x + 1]
                                    || texels[i + x] != texels[i + x + 512]
                            })
                            .count()
                    })
                    .sum::<usize>()
                    > 150
            );
            for image in [&relief, &finish] {
                assert_eq!(image.width(), 128);
                assert_eq!(image.texture_descriptor.mip_level_count, 8);
            }
            assert!(finish
                .data
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .all(|v| v[1] >= 169 && v[2] == 0));
        }
        assert_eq!(seen.len(), 10);
    }
}
