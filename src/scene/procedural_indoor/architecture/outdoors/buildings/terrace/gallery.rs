//! Inward-facing storeys on the gallery roof. The street and the court use
//! the same closed recesses and finishes. No additional transmissive layers.
use super::*;
use crate::scene::procedural_indoor::envelope::courtyard::Wing;

pub(crate) fn gallery_wing(a: &mut Assembly, w: &Wing) {
    let mut r = stream(w.stock, u64::from_le_bytes(*b"BayFaces"));
    let masonry = [
        Surface::Paint,
        Surface::Concrete,
        Surface::Terracotta,
        Surface::WoodEdge,
    ][r.random_range(0..4)];
    let mut stock = Stock::sample(w.stock, masonry);
    stock.screens = Screens::sample(w.stock);
    let front = Face {
        stitched: w.stitched,
        origin: w.origin,
        normal: w.normal,
        axis: Vec3::Y.cross(w.normal),
    };
    let courses = w.height() - w.cap;
    let cap = finish(Surface::Metal, "other_structure", w.stock);
    let coping = |a: &mut Assembly, face: &Face, half: f32| {
        face.panel(
            a.part(Surface::Metal, &cap),
            Vec2::new(-half, courses),
            Vec2::new(half, w.height()),
            0.,
        );
    };
    let half = w.width * 0.5;
    if r.random_bool(0.48) {
        ribbon(a, &front, w, &stock, &mut r);
    } else {
        let count = (w.width / r.random_range(3.4..5.8)).round().clamp(1., 5.) as usize;
        let span = w.width / count as f32;
        let pattern = r.random();
        for k in 0..count {
            let face = Face {
                origin: front.origin + front.axis * ((k as f32 + 0.5) * span - half),
                ..front
            };
            // Repeat the structural grid across a floor, including sill height.
            bays(
                a,
                &face,
                Vec2::new(span, w.pitch),
                w.levels,
                false,
                &stock,
                &mut stream(pattern, 0),
            );
        }
    }
    coping(a, &front, half);
    for sign in [-1., 1.] {
        let side = Face {
            stitched: w.stitched,
            origin: front.point(Vec2::new(half * sign, 0.), w.depth * 0.5),
            axis: -front.normal * sign,
            normal: front.axis * sign,
        };
        bays(
            a,
            &side,
            Vec2::new(w.depth, w.pitch),
            w.levels,
            false,
            &stock,
            &mut r,
        );
        coping(a, &side, w.depth * 0.5);
    }
    let rear = Face {
        stitched: w.stitched,
        origin: w.origin - front.normal * w.depth,
        axis: -front.axis,
        normal: -front.normal,
    };
    rear.panel(
        a.part(masonry, &stock.wall),
        Vec2::new(-half, 0.),
        Vec2::new(half, courses),
        0.,
    );
    coping(a, &rear, half);
    // The gallery slab below already closes the base of the volume.
    let point = |x, z| front.point(Vec2::new(x, w.height()), z);
    a.part(Surface::Metal, &cap).metric_quad(
        [
            point(-half, 0.),
            point(half, 0.),
            point(half, w.depth),
            point(-half, w.depth),
        ],
        Vec3::Y,
    );
}

/// A continuous recessed strip with shared mullions. Cut the pane and the
/// metal infill into complementary spans so no glass lies behind the bars.
fn ribbon(a: &mut Assembly, face: &Face, w: &Wing, stock: &Stock, r: &mut impl Rng) {
    let half = w.width * 0.5;
    let jamb = r.random_range(0.41..0.98);
    let rise = r.random_range(0.51..1.17);
    let lintel = w.pitch - r.random_range(0.34..0.77);
    let recess = r.random_range(0.105..0.255);
    let frame = r.random_range(0.041..0.086);
    let cols = ((w.width - 2. * jamb) / r.random_range(0.90..1.85))
        .round()
        .max(3.) as usize;
    let width = (w.width - 2. * jamb + frame) / cols as f32;
    for level in 0..w.levels {
        let y = level as f32 * w.pitch;
        let limits = Aperture {
            lo: Vec2::new(-half, y),
            hi: Vec2::new(half, y + w.pitch),
        };
        let strip = Aperture {
            lo: Vec2::new(-half + jamb, y + rise),
            hi: Vec2::new(half - jamb, y + lintel),
        };
        let outer = strip.expanded(frame);
        outer.wall(
            face,
            a.part(stock.masonry, &stock.wall),
            &limits,
            recess + 0.025,
            true,
        );
        let metal = a.part(Surface::Metal, &stock.jamb);
        strip.sash(face, metal, &outer, recess - frame, frame);
        for col in 0..cols {
            let x = strip.lo.x + col as f32 * width;
            let pane = Aperture {
                lo: Vec2::new(x, strip.lo.y),
                hi: Vec2::new(x + width - frame, strip.hi.y),
            };
            stock.window(a, face, &pane, recess);
            let metal = a.part(Surface::Metal, &stock.jamb);
            if col > 0 {
                let bar = Aperture {
                    lo: Vec2::new(x - frame, strip.lo.y),
                    hi: Vec2::new(x, strip.hi.y),
                };
                face.panel(metal, bar.lo, bar.hi, recess - frame);
                face.return_panel(metal, &pane, 3, recess - frame, recess);
            }
            if col + 1 < cols {
                face.return_panel(metal, &pane, 1, recess - frame, recess);
            }
        }
    }
}

/// The head box is concealed in the lintel. The fabric and short bottom
/// weight fit inside even the shallowest (14 mm) frame rebate. A shared
/// stock keeps one elevation coherent, but its occupants set the drops.
pub(super) struct Screens {
    seed: u64,
    fabric: String,
    rail: String,
    typical: f32,
}

impl Screens {
    pub(super) fn sample(seed: u64) -> Option<Self> {
        let mut r = stream(seed, u64::from_le_bytes(*b"WingMesh"));
        r.random_bool(0.67).then(|| Self {
            seed: r.random(),
            fabric: finish(Surface::FabricAlt, "blinds", seed),
            rail: finish(Surface::Metal, "blinds", seed),
            typical: r.random_range(0.16..0.78),
        })
    }

    pub(super) fn lower(&self, a: &mut Assembly, face: &Face, pane: &Aperture, depth: f32) {
        // Bays repeat the same structural RNG. Use the installed jamb's
        // position in the building frame so repeated bays can vary.
        let mm = (face.point(pane.lo, 0.) * 1000.).round().as_ivec3();
        let [x, y, z] = mm.to_array().map(|v| u64::from(v as u16));
        let id = x | (y << 16) | (z << 32);
        let mut r = stream(self.seed, id);
        let fraction = (self.typical + r.random_range(-0.46..0.42)).min(0.965);
        if fraction < 0.09 || r.random_bool(0.18) {
            return;
        }
        let bottom = pane.hi.y - fraction * (pane.hi.y - pane.lo.y);
        let rail = Aperture {
            lo: Vec2::new(pane.lo.x, bottom),
            hi: Vec2::new(pane.hi.x, bottom + 0.028),
        };
        face.panel(
            a.part(Surface::FabricAlt, &self.fabric),
            Vec2::new(pane.lo.x, rail.hi.y),
            pane.hi,
            depth - 0.008,
        );
        let weight = a.part(Surface::Metal, &self.rail);
        face.panel(weight, rail.lo, rail.hi, depth - 0.008);
        let end = Vec2::new(rail.hi.x, rail.lo.y);
        weight.metric_quad(
            [
                face.point(rail.lo, depth - 0.008),
                face.point(end, depth - 0.008),
                face.point(end, depth),
                face.point(rail.lo, depth),
            ],
            Vec3::NEG_Y,
        );
    }
}
