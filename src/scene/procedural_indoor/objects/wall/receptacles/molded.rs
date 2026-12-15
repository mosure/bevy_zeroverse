//! Installed outlets, built as a continuous skin from the wall to the bottoms
//! of the contacts. The bank owns every mating dimension and cable endpoint.
use super::*;
use crate::scene::procedural_indoor::{
    domain::seed_unit,
    objects::electrical::{directions, edge, polarized, three_pin, Rect},
};

mod cover;
mod sheet;
mod well;

pub(super) const VERSION: u32 = 477;
const SIDES: usize = 24;
const ARC_END: usize = SIDES / 2;
const GROUND: usize = ARC_END + 3;

pub(super) fn build(b: &OutletBank, a: &mut Assembly, o: &IndoorObject) {
    let label = o.kind.class_name();
    let bodies: [Rect; 3] = std::array::from_fn(|i| Rect::new(b.slot_center(i), b.module_size));
    let bodies = &bodies[..b.plate_slots()];
    let plate = b.face_z_m - 0.0012;
    cover::build(b, a, o, bodies, plate);

    let skin = a.part(b.insert, label);
    for (i, &body) in bodies.iter().enumerate() {
        let blank = b.blank_slot == Some(i);
        let front = if blank { plate + 0.00075 } else { b.face_z_m };
        edge(skin, body, plate, body, front, false);
        if blank {
            body.face(skin, front);
        }
    }
    for (slot, &body) in bodies.iter().enumerate() {
        if b.blank_slot == Some(slot) {
            continue;
        }
        let gang = slot - usize::from(b.blank_slot.is_some_and(|blank| slot > blank));
        module(b, a, label, body, gang, o.seed);
    }
}

// Budget vertices and triangles once per material. The cover, the inserts
// and the controls may all share a finish. Leave small allowances for a
// row of USB apertures or a blank module without sizing for three full bays.
fn reserve(b: &OutletBank, a: &mut Assembly, label: &str, corners: usize) {
    let n = b.gangs;
    let slots = b.plate_slots();
    let blank = slots - n;
    let screws = usize::from(b.screws);
    let usb = usize::from(b.usb);
    let buttons = usize::from(b.switched) * n;
    let clips = usize::from(b.face == OutletFace::RoundWell) * n;
    let (skin, ink) = match b.face {
        OutletFace::Polarized => ([54 * b.rows, 52 * b.rows], [115 * b.rows, 63 * b.rows]),
        OutletFace::RoundWell => ([240, 206], [148, 140]),
        OutletFace::ThreePin => ([40, 42], [60, 30]),
    };
    let parts = [
        (
            b.finish,
            10 * corners + 4 + 4 * slots + 36 * screws,
            6 * corners + 2 + 6 * slots + 44 * screws,
        ),
        (
            b.insert,
            (skin[0] + 6 * usb) * n + 20 * blank,
            (skin[1] + 10 * usb) * n + 10 * blank,
        ),
        (
            Surface::Ink,
            (ink[0] + 20 * usb) * n,
            (ink[1] + 10 * usb) * n,
        ),
        (
            Surface::Metal,
            18 * screws + 64 * clips,
            16 * screws + 32 * clips,
        ),
        (Surface::Plastic, 20 * buttons, 10 * buttons),
    ];
    for (i, &(material, mut vertices, mut triangles)) in parts.iter().enumerate() {
        if vertices == 0 || parts[..i].iter().any(|p| p.0 == material) {
            continue;
        }
        for &(other, v, t) in &parts[i + 1..] {
            if material == other {
                vertices += v;
                triangles += t;
            }
        }
        a.part(material, label)
            .reserve_mesh(vertices, 3 * triangles);
    }
}

fn module(b: &OutletBank, a: &mut Assembly, label: &str, body: Rect, gang: usize, seed: u64) {
    let z = b.face_z_m;
    let port = |row: usize| b.socket_local(gang * b.rows + row).unwrap().truncate();
    let c = port(0);
    let center = b.gang_center(gang);
    let h = if b.rows == 2 {
        center.y
    } else {
        body.hi.y - b.module_size.y * 0.13
    };
    let feature = |offset: f32, height: f32| {
        Rect::new(
            Vec2::new(center.x + offset * b.module_size.x, h),
            Vec2::new(0.009, height),
        )
    };
    let usb = feature(if b.switched { -0.18 } else { 0. }, 0.0033);
    let button = feature(if b.usb { 0.21 } else { 0. }, 0.008);
    let pair = [usb, button];
    let features = match (b.usb, b.switched) {
        (true, true) => &pair[..],
        (true, false) => std::slice::from_ref(&usb),
        (false, true) => std::slice::from_ref(&button),
        _ => &[],
    };
    let panel = |g: &mut Geometry, lower: &[Rect], upper: &[Rect]| {
        if features.is_empty() {
            sheet::panel(g, body, z, &[lower, upper]);
        } else {
            sheet::panel(g, body, z, &[lower, upper, features]);
        }
    };
    let face = a.part(b.insert, label);
    match b.face {
        OutletFace::ThreePin => {
            let pins = three_pin(c, 1.);
            panel(face, &pins[..2], &pins[2..]);
            let ink = a.part(Surface::Ink, label);
            for pin in pins {
                pocket(ink, pin, z);
            }
        }
        OutletFace::Polarized => {
            let first = Polarized::at(c);
            if b.rows == 2 {
                let last = Polarized::at(port(1));
                let bottom = std::slice::from_ref(&first.frame);
                let top = std::slice::from_ref(&last.frame);
                if b.usb {
                    sheet::panel(
                        face,
                        body,
                        z,
                        &[bottom, &first.pins, features, top, &last.pins],
                    );
                } else {
                    sheet::panel(face, body, z, &[bottom, &first.pins, top, &last.pins]);
                }
                last.build(b, a, label);
            } else {
                panel(face, &[first.frame], &first.pins);
            }
            first.build(b, a, label);
        }
        OutletFace::RoundWell => {
            let opening = Rect::new(c, Vec2::splat(0.042));
            if b.usb {
                sheet::panel(face, body, z, &[&[opening], features]);
            } else {
                sheet::panel(face, body, z, &[&[opening]]);
            }
            well::build(b, a, label, c, opening);
        }
    }
    if b.usb {
        pocket(a.part(Surface::Ink, label), usb, z);
    }
    if b.switched {
        let u = seed_unit(seed ^ u64::from_le_bytes(*b"JackTilt") ^ gang as u64) as f32;
        rocker(a.part(Surface::Plastic, label), button, z, u);
    }
}

fn pocket(g: &mut Geometry, hole: Rect, z: f32) {
    edge(g, hole, z, hole, z - 0.0017, true);
    hole.face(g, z - 0.0017);
}

struct Polarized {
    pins: [Rect; 2],
    center: Vec2,
    frame: Rect,
}

impl Polarized {
    fn at(c: Vec2) -> Self {
        let (pins, center) = polarized(c, 1.);
        Self {
            center,
            frame: Rect::new(center, Vec2::splat(0.0064)),
            pins,
        }
    }
    fn build(&self, b: &OutletBank, a: &mut Assembly, label: &str) {
        let z = b.face_z_m;
        let dirs = directions(SIDES as u32);
        // Keep the full curved arc. The straight sides and sole need just
        // two additional corners and meet a D-shaped bottom without overhang.
        let rim: [Vec2; GROUND] = std::array::from_fn(|i| {
            let d = match i {
                0 => Vec2::X,
                ARC_END => Vec2::NEG_X,
                j if j < ARC_END => dirs[j],
                j if j == ARC_END + 1 => Vec2::NEG_ONE,
                _ => Vec2::new(1., -1.),
            };
            self.center + d * 0.00255
        });
        sheet::collar(a.part(b.insert, label), self.frame, rim, z, false);
        let ink = a.part(Surface::Ink, label);
        for pin in self.pins {
            pocket(ink, pin, z);
        }
        for i in 0..GROUND {
            let p = rim[i];
            let q = rim[(i + 1) % GROUND];
            ink.metric_quad(
                [
                    p.extend(z),
                    q.extend(z),
                    q.extend(z - 0.0017),
                    p.extend(z - 0.0017),
                ],
                (q - p).perp().extend(0.),
            );
        }
        sheet::cap(ink, &rim, z - 0.0017, true);
    }
}

fn rocker(g: &mut Geometry, opening: Rect, z: f32, u: f32) {
    let base = opening.corners().map(|p| p.extend(z));
    let c = (opening.lo + opening.hi) * 0.5;
    let slope = if u < 0.5 {
        -0.055 - u * 0.11
    } else {
        0.055 + (u - 0.5) * 0.11
    };
    let top = base.map(|p| {
        let q = (p.xy() - c) * 0.89;
        (c + q).extend(z + 0.00135 + q.y * slope)
    });
    for i in 0..4 {
        let j = (i + 1) % 4;
        g.metric_quad(
            [base[i], base[j], top[j], top[i]],
            (base[i].xy() - base[j].xy()).perp().extend(0.),
        );
    }
    g.metric_quad(top, Vec3::Z);
}
