//! Adjacent switches in a row share a mold. The first cap in the run is
//! already in the output buffer and supplies the vertex and index template.
use super::*;

struct Stamp {
    row: f32,
    units: Vec2,
    glyph: u8,
    center: Vec2,
    vertex: usize,
    index: usize,
}

pub(super) struct Bank {
    profile: Option<Profile>,
    home: f32,
    last: Option<Stamp>,
}

impl Bank {
    pub(super) fn new(o: &IndoorObject, caps: &Caps, function: bool, version: u32) -> Self {
        Self {
            profile: (version >= profile::INTRODUCED).then(|| Profile::sample(o, caps.height)),
            home: layout::rows(function) - 2.5,
            last: None,
        }
    }

    /// Mesh copies are in field coordinates and may only be shared within one case half.
    pub(super) fn start_field(&mut self) {
        self.last = None;
    }

    pub(super) fn draw(&mut self, g: &mut Geometry, caps: &Caps, field: &Field, key: layout::Key) {
        if field.half.is_some_and(|right| right != key.right) {
            return;
        }
        let midpoint = key.at + key.size * 0.5;
        let center = field.first + field.pitch * midpoint;
        let size = field.pitch * key.size - caps.gap;
        let Some(profile) = self.profile else {
            legacy::build(g, caps, field, key.legend, center, size);
            return;
        };
        let row = if profile.family == profile::Family::Sculpted {
            (midpoint.y - self.home) / 2.5
        } else {
            0.
        };
        if let Some(last) = self.last.as_ref().filter(|last| {
            last.units == key.size
                && last.row == row
                && (last.glyph == b' ') == (key.legend == b' ')
        }) {
            last.imprint(g, field, center, key.legend);
            return;
        }
        self.last = Some(Stamp {
            row,
            units: key.size,
            glyph: key.legend,
            center,
            vertex: g.positions.len(),
            index: g.indices.len(),
        });
        cap::build(g, caps, field, key.legend, center, size, (profile, row));
    }
}

impl Stamp {
    fn imprint(&self, g: &mut Geometry, field: &Field, center: Vec2, glyph: u8) {
        let base = g.positions.len();
        let d = center - self.center;
        let shift = field.frame.rotation * Vec3::new(d.x, -field.slope * d.y, d.y);
        let vertices = self.vertex..self.vertex + cap::VERTICES;
        g.positions.extend_from_within(vertices.clone());
        for p in &mut g.positions[base..] {
            *p = (Vec3::from_array(*p) + shift).to_array();
        }
        g.normals.extend_from_within(vertices.clone());
        g.uvs.extend_from_within(vertices);
        if glyph != self.glyph {
            let tile = keycaps::uv(glyph, Vec2::ZERO) - keycaps::uv(self.glyph, Vec2::ZERO);
            for uv in &mut g.uvs[base + cap::CROWN.start..base + cap::CROWN.end] {
                *uv = (Vec2::from_array(*uv) + tile).to_array();
            }
        }
        let first_index = g.indices.len();
        g.indices
            .extend_from_within(self.index..self.index + cap::INDICES);
        let offset = (base - self.vertex) as u32;
        for i in &mut g.indices[first_index..] {
            *i += offset;
        }
    }
}
