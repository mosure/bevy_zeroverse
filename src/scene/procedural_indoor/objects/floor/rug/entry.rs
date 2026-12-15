//! Loose entrance mat with a sloped rubber perimeter and a single inset facing.
//! The footprint, visible skins and audit all use the same metric cut.
use super::*;

pub(crate) const VERSION: u32 = 358;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[repr(u32)]
pub enum Stock {
    NeedlePunch = 10,
    Coir,
    Scraper,
}

impl Stock {
    pub(crate) const ALL: [Self; 3] = [Self::NeedlePunch, Self::Coir, Self::Scraper];

    pub(crate) fn of(o: &IndoorObject) -> Option<Self> {
        if o.kind != ObjectKind::Rug {
            return None;
        }
        match o.variant {
            10 => Some(Self::NeedlePunch),
            11 => Some(Self::Coir),
            12 => Some(Self::Scraper),
            _ => None,
        }
    }

    pub(crate) fn finish(self) -> (Surface, usize) {
        match self {
            Self::NeedlePunch => (Surface::FabricAlt, 2210),
            Self::Coir => (Surface::FabricAlt, 2211),
            Self::Scraper => (Surface::Rubber, 2212),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::NeedlePunch => "floormat#finish2210#uv_local",
            Self::Coir => "floormat#finish2211#uv_local",
            Self::Scraper => "floormat#finish2212#uv_local",
        }
    }
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct EntryMat {
    pub stock: Stock,
    pub border_m: f32,
    pub ramp_m: f32,
    pub corner_clip_m: f32,
}

pub fn parameters(o: &IndoorObject) -> Option<EntryMat> {
    let stock = Stock::of(o)?;
    let mut r = stream(o.seed, u64::from_le_bytes(*b"MatSkirt"));
    let border_m = r
        .random_range(0.022_f32..0.065)
        .min(o.size.x.min(o.size.z) * 0.12);
    Some(EntryMat {
        stock,
        border_m,
        ramp_m: (o.size.y * r.random_range(1.8..3.8)).min(border_m * 0.85),
        corner_clip_m: corner_clip(o),
    })
}

fn corner_clip(o: &IndoorObject) -> f32 {
    stream(o.seed, u64::from_le_bytes(*b"MatNotch"))
        .random_range(0.009_f32..0.048)
        .min(o.size.x.min(o.size.z) * 0.10)
}

fn octagon(half: Vec2, c: f32) -> [Vec2; 8] {
    let Vec2 { x, y } = half;
    [
        [x, y - c],
        [x - c, y],
        [-x + c, y],
        [-x, y - c],
        [-x, -y + c],
        [-x + c, -y],
        [x - c, -y],
        [x, -y + c],
    ]
    .map(Vec2::from_array)
}

pub(super) fn outline(o: &IndoorObject) -> [Vec2; 8] {
    octagon(o.size.xz() * 0.5, corner_clip(o))
}

fn cap(g: &mut Geometry, ring: &[Vec3; 8], normal: Vec3) {
    let base = g.positions.len() as u32;
    for p in ring {
        g.positions.push(p.to_array());
        g.normals.push(normal.to_array());
        g.uvs.push(p.xz().to_array());
    }
    for i in 1..7 {
        let mut tri = [base, base + i, base + i + 1];
        if normal.y > 0. {
            tri.swap(1, 2);
        }
        g.indices.extend(tri);
    }
}

pub(super) fn build(a: &mut Assembly, o: &IndoorObject, p: EntryMat) {
    let ring = |inset: f32, y: f32| {
        let half = o.size.xz() * 0.5 - Vec2::splat(inset);
        let clip = p.corner_clip_m.min(half.min_element() * 0.4);
        octagon(half, clip).map(|v| Vec3::new(v.x, y, v.y))
    };
    let foot = ring(0., 0.);
    let shoulder = ring(p.ramp_m, o.size.y);
    let insert = ring(p.border_m, o.size.y);
    let rubber = a.part(Surface::Rubber, "floormat");
    cap(rubber, &foot, Vec3::NEG_Y);
    for i in 0..8 {
        let j = (i + 1) % 8;
        rubber.metric_quad([foot[i], shoulder[i], shoulder[j], foot[j]], Vec3::Y);
        rubber.metric_quad([shoulder[i], insert[i], insert[j], shoulder[j]], Vec3::Y);
    }
    cap(
        a.part(p.stock.finish().0, p.stock.label()),
        &insert,
        Vec3::Y,
    );
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod capture_tests;
#[cfg(test)]
mod tests;
