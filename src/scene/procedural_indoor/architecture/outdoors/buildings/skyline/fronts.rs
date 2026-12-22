//! Floors and windows of the distant row. Projecting access decks have
//! full-height glazed doors and guards. Keep the tree and retail options
//! on unobstructed frontages.
use super::balcony::Balcony;
use super::*;

impl Plot {
    pub(super) fn facade(
        &self,
        a: &mut Assembly,
        face: &Face,
        half: f32,
        paving: f32,
        tangent: f32,
    ) -> bool {
        let Self {
            pitch,
            levels,
            top,
            seed,
            wall,
            ..
        } = *self;
        let mut r = stream(seed, u64::from_le_bytes(*b"FarBays1"));
        let body = &self.body;
        let trim = finish(Surface::Metal, "other_structure", seed);
        let mut panes = stream(seed, u64::from_le_bytes(*b"SkyGlass"));
        let family = panes.random_range(0..4);
        let blinds = panes.random_range(0.04..0.68);
        let curtains = stream(seed, u64::from_le_bytes(*b"BayLinen")).random_range(0.16..0.74);
        let coping = top - 0.085;
        face.panel(
            a.part(Surface::Metal, &trim),
            Vec2::new(-half, coping),
            Vec2::new(half, top),
            0.,
        );
        let columns = (2. * half / r.random_range(1.68..3.18))
            .round()
            .clamp(1., 6.) as usize;
        let cell = 2. * half / columns as f32;
        let width = cell * r.random_range(0.45..0.84);
        let h = pitch * r.random_range(0.42..0.76);
        let sill = (pitch - h) * r.random_range(0.39..0.63);
        let reveal = r.random_range(0.072..0.20);
        let ledge = r.random_bool(0.48);
        let mullions = width > 1.18 && r.random_bool(0.71);
        let entry = r.random_range(0..columns + 1);
        let mut frontage = stream(seed, u64::from_le_bytes(*b"SkyPorch"));
        let shop = paving > 0.82 && frontage.random_bool(0.31);
        let balcony = if !shop && levels > 1 && frontage.random_bool(0.46) {
            Balcony::fit(&mut frontage, columns, half, paving, tangent)
        } else {
            None
        };
        for level in 0..levels {
            let low = pitch * level as f32;
            let high = if level + 1 == levels {
                coping
            } else {
                pitch * (level + 1) as f32
            };
            if level == 0 && shop {
                let offset = WALK - BASE - 0.045;
                let ground = Face {
                    origin: face.origin + Vec3::Y * offset,
                    ..*face
                };
                terrace::shop(
                    a,
                    &ground,
                    seed,
                    wall,
                    Vec2::new(2. * half, high - offset),
                    paving,
                    tangent,
                );
                continue;
            }
            let deck = balcony.filter(|_| level > 0);
            if let Some(b) = deck {
                let slab = finish(Surface::Concrete, "other_structure", seed);
                b.build(a, face, low, &slab, &trim);
            } else if ledge && level > 0 {
                face.block(
                    a.part(Surface::Metal, &trim),
                    Vec3::new(0., low, -0.038),
                    Vec3::new(2. * half - 0.11, 0.11, 0.098),
                );
            }
            for j in 0..columns {
                let edge = |index| cell * index as f32 - half;
                let bay = Aperture {
                    lo: Vec2::new(edge(j), low),
                    hi: Vec2::new(edge(j + 1), high),
                };
                let access = deck.filter(|b| b.bay == j);
                let gate = level == 0 && entry == j;
                let door = gate || access.is_some();
                let (opening, bottom, height) = if let Some(b) = access {
                    (b.opening, 0.035, 2.16)
                } else if gate {
                    ((cell * 0.75).clamp(0.86, 1.67), WALK - BASE + 0.026, 2.22)
                } else {
                    (width, sill, h)
                };
                let lo = bay.lo + Vec2::new(0.5 * (cell - opening), bottom);
                let win = Aperture {
                    lo,
                    hi: lo + Vec2::new(opening, height),
                };
                win.wall(face, a.part(wall, body), &bay, reveal, false);
                use glazing::Covering;
                let shade = if !door && panes.random_bool(blinds) {
                    if panes.random_range(0_usize..=1) == 0 {
                        Covering::HalfBlind
                    } else {
                        Covering::LowBlind
                    }
                } else if panes.random_bool(curtains) {
                    Covering::Drapes
                } else {
                    Covering::Bare
                };
                let pane = glazing::chart(family, shade, seed, level, j);
                win.sealed_pane(face, a, reveal, pane, door);
                if mullions && !door || door && opening > 1.42 {
                    let at = win.lo.midpoint(win.hi);
                    face.block(
                        a.part(Surface::Metal, &trim),
                        Vec3::new(at.x, at.y, reveal - 0.018),
                        Vec3::new(0.069, height + 0.008, 0.05),
                    );
                }
            }
        }
        !shop && balcony.is_none()
    }
}
