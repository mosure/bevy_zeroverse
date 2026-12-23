//! Ground-floor use along the far edge of a terrace. Tenancies share the
//! building's structural grid and palette. A display bay can reach down
//! towards the pavement. Set the door and glazing heads together.
use super::*;
use crate::scene::procedural_indoor::materials::exterior::shade_labels;

pub(super) struct Front {
    pub width: f32,
    pub lintel: f32,
    pub display: Option<f32>,
    glazing: Option<Vec2>,
    hand: f32,
    pull: f32,
    light: String,
    hood: Option<Hood>,
    lot_inset: f32,
}

struct Hood {
    fabric: Option<[String; 2]>,
    height: f32,
    fall: f32,
    depth: f32,
    drop: f32,
    width: f32,
    panels: usize,
}

impl Front {
    pub(super) fn sample(row: &Terrace, i: usize, pitch: f32, plot: f32, apron: f32) -> Self {
        Self::for_lot(row.seed, row.finish_seed, i, pitch, plot, apron)
    }
    pub(super) fn for_lot(
        seed: u64,
        finish_seed: u64,
        i: usize,
        pitch: f32,
        plot: f32,
        apron: f32,
    ) -> Self {
        let mut r = stream(seed, u64::from_le_bytes(*b"BayDoors") + i as u64);
        let retail = r.random_bool(0.46);
        let display = retail.then(|| r.random_range(0.19..0.67));
        let lintel = r.random_range(2.09..=2.38_f32.min(pitch - 0.48));
        let glazing = (retail || r.random_bool(0.57)).then(|| {
            Vec2::new(
                r.random_range(0.108..0.184),
                if retail {
                    r.random_range(0.18..0.48)
                } else {
                    r.random_range(0.73..1.42)
                },
            )
        });
        let hood = r.random_bool(if retail { 0.79 } else { 0.36 }).then(|| {
            let broad = retail || r.random_bool(0.32);
            let width = if broad {
                plot - r.random_range(0.11..0.28)
            } else {
                r.random_range(1.17..1.74)
            };
            let fabric = (broad && r.random_bool(0.76)).then(|| shade_labels(r.random()));
            let depth = r.random_range(0.54..=1.25_f32.min(apron - 0.061));
            let height = pitch - r.random_range(0.085..0.18);
            let drop = if fabric.is_some() {
                r.random_range(0.074..0.137)
            } else {
                r.random_range(0.057..0.106)
            };
            // The bottom of the valance clears the entire open doorway.
            let slope = if fabric.is_some() {
                r.random_range(0.20..0.51)
            } else {
                r.random_range(0.02..0.16)
            };
            let fall = (depth * slope).min(height - drop - lintel - 0.136);
            let panels = match &fabric {
                Some([a, b]) if a != b => {
                    (width / r.random_range(0.26..0.54)).round().clamp(3., 10.) as usize
                }
                _ => 1,
            };
            Hood {
                fabric,
                height,
                fall,
                depth,
                drop,
                width,
                panels,
            }
        });
        Self {
            width: r.random_range(0.848..1.234),
            lintel,
            display,
            glazing,
            hood,
            lot_inset: 0.,
            pull: r.random_range(0.16..0.57),
            hand: if r.random() { -1. } else { 1. },
            light: finish(Surface::Glass, "door", finish_seed),
        }
    }

    pub(super) fn keep_inside(&mut self, tangent: f32) {
        if let Some(h) = &self.hood {
            self.lot_inset = h.depth * tangent;
        }
    }

    pub(super) fn entrance(
        &self,
        a: &mut Assembly,
        face: &Face,
        door: &Aperture,
        depth: f32,
        stock: &Stock,
        width: f32,
    ) {
        let panel = a.part(Surface::Paint, &stock.door);
        if let Some(inset) = self.glazing {
            let light = Aperture {
                lo: door.lo + inset,
                hi: door.hi - Vec2::new(inset.x, 0.14),
            };
            // Replace the centre of the leaf with opaque exterior glazing.
            // The 11 mm rebate leaves 6 mm to the sealed rear of the reveal.
            light.sash(face, panel, door, depth, 0.011);
            light.pane(face, a.part(Surface::Glass, &self.light), depth + 0.011);
        } else {
            door.pane(face, panel, depth);
        }
        let x = (door.lo.x + door.hi.x) * 0.5;
        let rail = (door.hi.x - door.lo.x) * 0.5 - 0.062;
        let trim = a.part(Surface::Metal, &stock.door_jamb);
        face.block(
            trim,
            Vec3::new(x + self.hand * rail, 1.07, depth - 0.022),
            Vec3::new(0.034, self.pull, 0.055),
        );
        if let Some(hood) = &self.hood {
            hood.build(a, face, x, width - 2. * self.lot_inset);
        }
    }
}

impl Hood {
    fn build(&self, a: &mut Assembly, face: &Face, door: f32, plot: f32) {
        let width = self.width.min(plot - 0.086);
        let margin = (plot - width) * 0.5 - 0.039;
        let x = door.clamp(-margin, margin);
        let low = self.height - self.fall;
        let head = |u, y| face.point(Vec2::new(u, self.height - y), 0.009);
        let tip = |u, y| face.point(Vec2::new(u, low - y), -self.depth);
        let edge = |i: usize| x + width * (i as f32 / self.panels as f32 - 0.5);
        // Adjacent gores meet on common edges. Only the two exposed ends
        // have returns. The underside is visible from the lower decks.
        for i in 0..self.panels {
            let g = if let Some(labels) = &self.fabric {
                a.part(Surface::FabricAlt, &labels[i % 2])
            } else {
                a.part(Surface::Metal, "other_structure")
            };
            let (l, r) = (edge(i), edge(i + 1));
            let h = self.drop;
            g.metric_quad([head(l, 0.), head(r, 0.), tip(r, 0.), tip(l, 0.)], Vec3::Y);
            g.metric_quad([head(l, h), head(r, h), tip(r, h), tip(l, h)], Vec3::NEG_Y);
            g.metric_quad([tip(l, 0.), tip(r, 0.), tip(r, h), tip(l, h)], face.normal);
            for (u, side, end) in [
                (l, -face.axis, i == 0),
                (r, face.axis, i + 1 == self.panels),
            ] {
                if end {
                    g.metric_quad([head(u, 0.), tip(u, 0.), tip(u, h), head(u, h)], side);
                }
            }
        }
        // Paired support arms enter both solid masonry and the canopy.
        // Keep their anchors above the jamb even on the shortest storey.
        let hardware = a.part(Surface::Metal, "other_structure");
        for u in [edge(0) + 0.059, edge(self.panels) - 0.059] {
            let y = low - self.drop;
            let joint = 0.84;
            hardware.tube(
                &[
                    face.point(Vec2::new(u, y - 0.012), 0.012),
                    face.point(
                        Vec2::new(u, self.height - self.fall * joint - 0.5 * self.drop),
                        -joint * self.depth,
                    ),
                ],
                0.018,
                4,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::architecture::outdoors::qualification::check;
    use std::collections::BTreeSet;

    #[test]
    fn patio_shopfronts_fit_their_reveals_and_keep_the_sidewalk_open() {
        let mut hoods = [0; 3];
        let mut glazing = [0; 3];
        let mut doors = BTreeSet::new();
        let mut max_cost = 0;
        for seed in 0..768 {
            let mut r = stream(seed, 0xe213);
            let plot = r.random_range(1.53..5.3);
            let apron = r.random_range(0.87..1.64);
            let pitch = r.random_range(2.76..3.35);
            let row = Terrace {
                center: Vec2::new(-10., 18.),
                size: Vec2::new(plot, 3.6),
                front: Vec2::from_angle(r.random_range(0.0..std::f32::consts::TAU)),
                apron,
                eaves_limit: 4.,
                seed,
                finish_seed: r.random(),
            };
            let face = Face {
                stitched: true,
                origin: row.center.extend(-0.075).xzy(),
                axis: row.axis().extend(0.).xzy(),
                normal: row.front.extend(0.).xzy(),
            };
            let stock = Stock::sample(row.finish_seed, Surface::Concrete);
            let entrance = Front::sample(&row, 0, pitch, plot, apron);
            let head = entrance.lintel;
            let half = entrance.width * 0.5;
            let edge = (plot * 0.5 - half - 0.2).max(0.);
            let x = r.random_range(-edge..=edge);
            let door = Aperture {
                lo: Vec2::new(x - half, 0.071),
                hi: Vec2::new(x + half, head),
            };
            let depth = r.random_range(0.074..0.240);
            doors.insert((head * 1000.).round() as i32);
            let mut a = Assembly::default();
            entrance.entrance(&mut a, &face, &door, depth, &stock, plot);
            max_cost = max_cost.max(check(&a));
            hoods[entrance
                .hood
                .as_ref()
                .map_or(0, |h| 1 + usize::from(h.fabric.is_some()))] += 1;
            glazing[usize::from(entrance.glazing.is_some())
                + usize::from(entrance.display.is_some())] += 1;
            for ((surface, label), part) in &a.parts {
                for xyz in &part.positions {
                    let v = Vec3::from_array(*xyz) - face.origin;
                    let u = v.dot(face.axis);
                    let d = v.dot(face.normal);
                    if label.starts_with("door") {
                        assert!(d < -0.01 && d > -depth - 0.016);
                        assert!(door.lo.x - 1e-5 <= u && u <= door.hi.x + 1e-5);
                        assert!(door.lo.y - 1e-5 <= v.y && v.y <= head + 1e-5);
                        if *surface == Surface::Glass {
                            assert!((d + depth + 0.011).abs() < 1e-5);
                        }
                    } else {
                        assert!(u.abs() < 0.5 * plot);
                        assert!(d < apron - 0.04 && d > -0.04);
                        assert!(v.y > head + 0.07 && v.y < pitch);
                    }
                }
            }
        }
        eprintln!("768 midground shopfronts [open, canopy, canvas] {hoods:?}, doors [solid, glazed, retail] {glazing:?}; peak {max_cost} triangles");
        assert!(doors.len() > 208);
        assert!(max_cost <= 158);
        assert!(hoods.into_iter().chain(glazing).all(|n| n > 72));
    }
}
