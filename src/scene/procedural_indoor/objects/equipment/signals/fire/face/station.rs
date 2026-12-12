use super::*;

#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) struct Guard {
    half_span: f32,
    sill: f32,
    rise: f32,
    projection: f32,
    gauge: f32,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) enum Mark {
    Bar(f32),
    Arrows(f32),
}

impl Mark {
    fn build(self, g: &mut Geometry, center: Vec2, card: Vec2, face: f32) {
        match self {
            Mark::Bar(width) => insert(
                g,
                center,
                Vec2::new(card.x * width, card.y * 0.091),
                face - 0.00024,
                face + 0.00034,
                0.97,
            ),
            Mark::Arrows(fraction) => {
                let r = card.min_element() * fraction;
                button(g, center.extend(face), r, 0.00042);
                for side in [-1., 1.] {
                    let mut arrow = [(-0.105, 0.), (0.105, -0.208), (0.105, 0.208)]
                        .map(|(x, y)| Vec2::new(side * x, y) * card);
                    lettering::contour(
                        g,
                        &mut arrow,
                        (center + Vec2::X * (0.28 * side * card.x)).extend(face + 0.00013),
                    );
                }
            }
        }
    }
}

pub(super) fn sample(r: &mut impl Rng, p: &FireProgram) -> Equipment {
    if p.style < 2 {
        Equipment::Lever {
            opening: r.random_range(0.08..0.17),
            grip: r.random_range(0.34..0.47),
            paired_fasteners: r.random_bool(0.4),
        }
    } else {
        Equipment::Panel {
            rim: r.random_range(0.035..0.09),
            mark: if r.random_bool(0.55) {
                Mark::Arrows(r.random_range(0.106..0.15))
            } else {
                Mark::Bar(r.random_range(0.28..0.5))
            },
            guard: (p.style == 3).then(|| Guard {
                half_span: r.random_range(0.411..0.425),
                sill: r.random_range(0.16..0.26),
                rise: r.random_range(0.71..0.729),
                projection: r.random_range(0.157..0.206),
                gauge: r.random_range(0.012..0.017),
            }),
        }
    }
}

// The inset on each side leaves room for the two short returns to enter the
// casing outside the control recess. One swept piece keeps the bends joined.
impl Guard {
    fn build(&self, g: &mut Geometry, case: &Case) {
        let s = case.s;
        let x = s.x * self.half_span;
        let y = case.center.y + s.y * (self.sill - 0.5);
        let top = case.center.y + s.y * (self.rise - 0.5);
        // Account for the outside of the tube on shallow, wide cases.
        let radius = (self.gauge * s.x).min(0.055 * s.z);
        let projection = (self.projection * s.z).min(0.237 * s.z - radius);
        let z = case.front + projection;
        let bend = (0.063 * s.x).min(0.44 * projection);
        let foot = case.front - 0.035 * s.z;
        let side = [
            Vec3::new(x, y, foot),
            Vec3::new(x, y, z - bend),
            Vec3::new(x, y + 0.3 * bend, z - 0.3 * bend),
            Vec3::new(x, y + bend, z),
            Vec3::new(x, top - bend, z),
            Vec3::new(x - bend, top, z),
        ];
        let path: [Vec3; 12] = std::array::from_fn(|i| {
            if i < 6 {
                side[i]
            } else {
                side[11 - i] * Vec3::new(-1., 1., 1.)
            }
        });
        g.tube(&path, radius, 8);
    }
}

// Back edges bed into the part below. Only the four returns and the exposed
// face are needed for a solid insert.
fn insert(g: &mut Geometry, center: Vec2, size: Vec2, back: f32, front: f32, taper: f32) {
    let face = Rect::new(center, size * taper);
    electrical::edge(g, Rect::new(center, size), back, face, front, false);
    face.face(g, front);
}

pub(super) fn build(a: &mut Assembly, case: &Case, equipment: Equipment, holes: &mut Vec<Rect>) {
    let s = case.s;
    let p = case.p;
    let center = case.center + Vec2::Y * (s.y * (p.control_center - 0.5));
    let size = s.xy() * Vec2::new(p.control_width, p.control_height);
    let hole = Rect::new(center, size);
    holes.push(hole);
    let f = case.front;
    let mut paired = false;
    match equipment {
        Equipment::Lever {
            opening,
            grip,
            paired_fasteners,
        } => {
            paired = paired_fasteners;
            let depth = opening * s.z;
            case.recesses(a, holes, depth);
            let g = a.part(Surface::Plastic, &case.finish);
            // A U pull with two bearings seated through the backing. Keep the
            // finger gap open and the measured actuator on its original plane.
            for side in [-1., 1.] {
                let pivot = center + size * Vec2::new(side * 0.388, 0.);
                insert(
                    g,
                    pivot,
                    size * Vec2::new(0.102, grip * 0.78),
                    f - depth - 0.001,
                    f + s.z * 0.104,
                    0.98,
                );
            }
            let bar = size * Vec2::new(0.92, grip);
            let top = f + 0.19 * s.z;
            let back = f + 0.079 * s.z;
            g.metric_quad(
                Rect::new(center, bar).corners().map(|v| v.extend(back)),
                Vec3::NEG_Z,
            );
            insert(g, center, bar, back, top, 0.93);
            case.text(
                a,
                lettering::Legend::Pull,
                bar * Vec2::new(0.72, 0.52),
                center.extend(top),
            );
            if p.style == 1 {
                let y = center.y + size.y * 0.5;
                insert(
                    a.part(Surface::Metal, case.label),
                    Vec2::Y * y,
                    size * Vec2::new(0.91, 0.155),
                    f - 0.001,
                    f + s.z * 0.091,
                    0.86,
                );
            }
        }
        Equipment::Panel { rim, mark, guard } => {
            case.recesses(a, holes, s.z * 0.072);
            let card = size - 2. * rim * size.min_element();
            let face = f + 0.00175;
            insert(
                a.part(Surface::Paper, case.label),
                center,
                card,
                f - 0.088 * s.z,
                face,
                0.97,
            );
            mark.build(a.part(Surface::Ink, case.label), center, card, face);
            if let Some(guard) = guard {
                guard.build(a.part(Surface::Metal, case.label), case);
            }
        }
        Equipment::Alarm { .. } => unreachable!(),
    }
    let seats: &[f32] = if paired { &[-0.31, 0.31] } else { &[0.] };
    let g = a.part(Surface::Chrome, case.label);
    for &x in seats {
        let screw = case.center + s.xy() * Vec2::new(x, -0.398);
        button(g, screw.extend(f), 0.024 * s.x.min(s.y), s.z * 0.027);
    }
}
