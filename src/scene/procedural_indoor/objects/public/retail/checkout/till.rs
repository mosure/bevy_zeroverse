//! Cashier-side slide fitted into the terminal bay. Local -Z faces the cashier.
use super::*;
use crate::scene::procedural_indoor::{
    materials::input_housing::Housing,
    motion::{construction::rigid, MotionKind},
};

pub(crate) const VERSION: u32 = 337;
const DRIVE: u64 = u64::from_le_bytes(*b"TillRail");

#[derive(Clone, Copy)]
pub(crate) struct CashDrawer {
    /// Midpoint of the closed front plate, in the checkout's local frame.
    pub(crate) front: Vec3,
    pub(crate) width: f32,
    pub(crate) height: f32,
    depth: f32,
    pub(crate) travel: f32,
    edges: [f32; 2],
    pull_x: f32,
    finish: Surface,
}

impl CashDrawer {
    pub(crate) fn sample(o: &IndoorObject, d: CheckoutStation, version: u32) -> Option<Self> {
        if version < VERSION || d.form == CheckoutForm::SelfCheckout {
            return None;
        }
        let [(cx, bay), _] = d.bays(o.size.x);
        let frontage = bay - 0.059;
        let mut r = stream(o.seed, u64::from_le_bytes(*b"CashDesk"));
        let frequency = if d.form == CheckoutForm::ApparelWrap {
            0.68
        } else {
            0.84
        };
        if frontage < 0.275 || !r.random_bool(frequency) {
            return None;
        }
        let width = r.random_range(0.305_f32..0.481).min(frontage - 0.018);
        let cx = cx - cx.signum() * 0.008;
        let slack = (frontage - width) * 0.5;
        let height = r.random_range(0.078..0.113);
        let depth = r.random_range(0.290_f32..0.435).min(o.size.z - 0.090);
        Some(Self {
            front: Vec3::new(
                cx + slack * r.random_range(-0.72..0.72),
                d.worktop_height_m - 0.035 - 0.005 - height * 0.5,
                -o.size.z * 0.5 + 0.034,
            ),
            width,
            height,
            depth,
            travel: depth * r.random_range(0.70..0.92),
            edges: [cx - frontage * 0.5, cx + frontage * 0.5],
            pull_x: width * r.random_range(-0.14..0.14),
            finish: if r.random_bool(0.60) {
                Surface::Metal
            } else {
                d.cabinet
            },
        })
    }

    pub(super) fn install(self, a: &mut Assembly, o: &IndoorObject, cabinet: Surface) {
        let f = self.front;
        // Independent fixed cheeks and shelf form a pocket behind the narrow reveal.
        for (lo, hi) in [
            (self.edges[0], f.x - self.width * 0.5 - 0.002),
            (f.x + self.width * 0.5 + 0.002, self.edges[1]),
        ] {
            if hi > lo {
                a.box_part(
                    cabinet,
                    COUNTER,
                    Vec3::new((lo + hi) * 0.5, f.y, f.z + self.depth * 0.5 - 0.010),
                    Vec3::new(hi - lo, self.height, self.depth),
                    0.,
                );
            }
        }
        a.box_part(
            cabinet,
            COUNTER,
            f + Vec3::new(0., -self.height * 0.5 - 0.007, self.depth * 0.5 + 0.018),
            Vec3::new(self.width + 0.004, 0.008, self.depth),
            0.,
        );
        let drive_seed = o.seed ^ DRIVE;
        let selected = a.motion_selected(MotionKind::Cabinet, drive_seed);
        let mut tray = Assembly::default();
        let front = if selected { &mut tray } else { &mut *a };
        front.box_part(
            self.finish,
            COUNTER,
            f,
            Vec3::new(self.width, self.height, 0.014),
            0.002,
        );
        let grip = self.width * 0.33;
        // Two standoffs leave a finger gap under the projecting horizontal lip.
        for hand in [-1., 1.] {
            front.box_part(
                Surface::Metal,
                COUNTER,
                f + Vec3::new(self.pull_x + hand * (grip * 0.5 - 0.007), 0.004, -0.012),
                Vec3::new(0.014, 0.010, 0.010),
                0.,
            );
        }
        front.box_part(
            Surface::Metal,
            COUNTER,
            f + Vec3::new(self.pull_x, 0.004, -0.021),
            Vec3::new(grip, 0.011, 0.008),
            0.002,
        );
        if selected {
            self.insert(&mut tray, o);
            let mut joint = rigid(
                MotionKind::Cabinet,
                drive_seed,
                Vec3::ZERO,
                Vec3::Y,
                0.,
                Vec3::NEG_Z * self.travel,
            );
            joint.slide_bounds = Some(Box::new(tray.bounds()));
            a.articulated(tray, joint);
        }
    }

    fn insert(self, a: &mut Assembly, o: &IndoorObject) {
        // Measure the liner from the top of the tray floor, with +Z toward the back.
        let p = self.front + Vec3::new(0., -self.height * 0.5 + 0.010, 0.007);
        let width = self.width - 0.012;
        let depth = self.depth - 0.007;
        let h = self.height * 0.61;
        let wall = 0.004;
        // The insert uses the same molded polymer or sheet-metal finish as the POS housing.
        let stock = Housing::for_object(o);
        let label = stock.component_case_label(COUNTER);
        let mut liner = |x, y, z, w, height, d| {
            a.box_part(
                stock.surface,
                &label,
                p + Vec3::new(x, y, z),
                Vec3::new(w, height, d),
                0.,
            );
        };
        liner(0., -wall * 0.5, depth * 0.5, width, wall, depth);
        for side in [-1., 1.] {
            liner(
                side * (width - wall) * 0.5,
                h * 0.5,
                depth * 0.5,
                wall,
                h,
                depth,
            );
        }
        let inside = width - 2. * wall;
        let mut r = stream(o.seed, u64::from_le_bytes(*b"TillLoad"));
        let split = depth * r.random_range(0.30..0.43);
        liner(0., h * 0.5, depth - wall * 0.5, inside, h, wall);
        liner(0., h * 0.41, split, inside, h * 0.82, wall);
        let notes = (inside / r.random_range(0.077..0.098))
            .floor()
            .clamp(3., 5.) as usize;
        let coins = r.random_range(3..=5);
        for (count, z, length) in [
            (
                notes,
                (depth - wall + split + wall * 0.5) * 0.5,
                depth - split - wall * 1.5,
            ),
            (coins, (split - wall * 0.5) * 0.5, split - wall * 0.5),
        ] {
            for i in 1..count {
                liner(
                    inside * (i as f32 / count as f32 - 0.5),
                    h * 0.38,
                    z,
                    wall,
                    h * 0.76,
                    length,
                );
            }
        }
        if r.random_bool(0.15) {
            return;
        } // Empty change tray.
        for i in 0..notes {
            if r.random_bool(0.25) {
                continue;
            }
            let cell = inside / notes as f32;
            let x = cell * (i as f32 + 0.5) - inside * 0.5;
            let h = r.random_range(0.0018..0.016);
            let length = (depth - split - 0.012).min(r.random_range(0.125..0.161));
            a.box_part(
                Surface::Paper,
                "paper",
                p + Vec3::new(
                    x + cell * r.random_range(-0.025..0.025),
                    h * 0.5,
                    split + 0.005 + length * 0.5,
                ),
                Vec3::new((cell - 0.009).min(r.random_range(0.060..0.075)), h, length),
                0.,
            );
            // Bent spring keepers pivot at the back rim and bear on the top note.
            if r.random_bool(0.68) {
                a.part(Surface::Metal, COUNTER).tube(
                    &[
                        p + Vec3::new(x, self.height * 0.45, depth - wall),
                        p + Vec3::new(x, self.height * 0.45, depth - wall - 0.016),
                        p + Vec3::new(x, h + 0.0016, split + length * 0.52),
                        p + Vec3::new(x, h + 0.0016, split + length * 0.46),
                    ],
                    0.0016,
                    6,
                );
            }
        }
        let cell = inside / coins as f32;
        let spacing = (split - wall * 0.5) / 3.;
        for i in 0..coins {
            let radius = r.random_range(0.0090_f32..0.0134).min(spacing * 0.43);
            let x = cell * (i as f32 + 0.5) - inside * 0.5;
            let n = r.random_range(0..=3);
            for j in 0..n {
                let height = 0.0016 * r.random_range(1..=5) as f32;
                let z = spacing * (j as f32 + 0.5 + r.random_range(-0.04..0.04));
                let slack = (cell * 0.5 - wall * 0.5 - radius).min(0.018);
                let center = p + Vec3::new(x + slack * r.random_range(-0.9..0.9), 0., z);
                a.part(Surface::Metal, COUNTER).lathe(
                    &[(radius, 0.), (radius, height), (0., height)],
                    8,
                    Transform::from_translation(center),
                );
            }
        }
    }
}
