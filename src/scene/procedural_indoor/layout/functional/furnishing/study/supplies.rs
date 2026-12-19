//! Secondary items arrive after the working space of every neighbour.
//! A borrowed book or pencil need not imply an open notebook or a laptop.
use super::*;
use crate::scene::procedural_indoor::clutter::pen_holder::case::Style;
use std::f32::consts::{FRAC_PI_2, PI};

impl Desk<'_> {
    pub(super) fn supplies(&self, scene: &mut IndoorManifest, places: &[Place]) {
        let mut class = stream(scene.seed, u64::from_le_bytes(*b"StudyKit"));
        // A common assignment can make textbooks or drawing materials
        // frequent in a room without dictating the contents of any desk.
        let reference = class.random_range(0.11..0.57);
        let portable = class.random_range(0.19..0.76);
        let shared = class.random_range(0.06..0.32);
        let activity = (0.14 + 0.71 * self.amount) * class.random_range(0.58..1.11);
        for seat in places {
            let mut r = stream(seat.seed, u64::from_le_bytes(*b"Borrowed"));
            let working = seat.laptop || seat.page;
            if r.random::<f32>() >= activity * if working { 0.81 } else { 1. } {
                continue;
            }
            let side = if r.random_bool(0.5) { 1. } else { -1. };
            let off = side * r.random_range(0.165..0.285);
            let centre = if working {
                off * 0.83
            } else {
                side * r.random_range(0.016..0.127)
            };
            let angle = r.random_range(-0.51..0.51);
            let setback = r.random_range(0.049..0.170);
            let support = self.support;
            let reference_book = r.random_bool(reference);
            // Supplies need not be mutually exclusive, even on a
            // one-person desk. Keep the maximum at two new items.
            let pair = r.random_bool(f64::from(self.amount) * 0.56);
            let kit = (seat.pencil || r.random_bool(portable)) && (!reference_book || pair);
            let pen =
                !seat.pencil && !(kit && reference_book) && (pair || (!reference_book && !kit));
            if reference_book {
                let width = r.random_range(0.108..0.185);
                let size = Vec3::new(
                    width,
                    r.random_range(0.013..0.038),
                    width * r.random_range(1.24..1.52),
                );
                let mut book = scene.candidate(
                    ObjectKind::Books,
                    support.position,
                    size,
                    support.yaw,
                    &mut r,
                );
                book.variant = literature::SINGLE_VOLUME;
                self.at_place(
                    scene,
                    seat,
                    book,
                    setback,
                    [(centre, angle), (-off, -0.63 * angle), (off, 0.24 * angle)],
                );
            }
            if kit {
                let cross = if r.random_bool(0.48) {
                    FRAC_PI_2
                } else {
                    -FRAC_PI_2
                };
                if r.random_bool(shared) {
                    self.place(
                        scene,
                        seat,
                        ObjectKind::PenHolder,
                        setback + 0.062,
                        [(off, angle), (-off, -angle)],
                        &mut r,
                    );
                } else {
                    let style = Style::sample(&mut r);
                    let size = style.size(&mut r);
                    let mut case = scene.candidate(
                        ObjectKind::PenHolder,
                        support.position,
                        size,
                        support.yaw,
                        &mut r,
                    );
                    case.variant = style as u32;
                    let tuck = side * 0.83 * off.abs();
                    let poses = [
                        (off, cross + angle),
                        (-off, cross - angle),
                        (tuck, cross + 0.25 * angle),
                        (centre, angle),
                    ];
                    if r.random_bool(0.45) {
                        self.at_place(scene, seat, case, setback, poses);
                    } else {
                        self.at_place(scene, seat, case, setback, poses.into_iter().rev());
                    }
                }
            }
            if pen {
                let turn = if r.random_bool(0.51) { 0. } else { PI };
                let roll = r.random_range(-1.4..1.4);
                self.place(
                    scene,
                    seat,
                    ObjectKind::Pencil,
                    setback,
                    [
                        (centre, turn + roll),
                        (off, turn + angle),
                        (-off, turn - angle),
                    ],
                    &mut r,
                );
            }
        }
    }
}
