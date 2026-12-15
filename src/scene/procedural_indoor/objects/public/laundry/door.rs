//! A front-loader pocket has a fixed boot and a glazed loading door on two bearings.
use super::*;
use crate::scene::procedural_indoor::{
    materials::glass::SheetGauge,
    motion::{construction::rigid, HingedPanel, MotionKind, PanelSource},
};

pub(super) mod legacy;
const N: u32 = cabinet::SIDES;
pub(super) const VERSION: u32 = 334;

#[derive(Clone, Copy)]
pub(super) struct Stock {
    sight: f32,
    dish: f32,
    grip_span: f32,
    paddle: bool,
    glass: SheetGauge,
}

impl Stock {
    pub(super) fn sample(o: &IndoorObject) -> Self {
        let mut r = stream(
            o.finish_seed.unwrap_or(o.seed),
            u64::from_le_bytes(*b"LoadDoor"),
        );
        Self {
            sight: r.random_range(0.76..0.85),
            dish: r.random_range(0.006..0.011),
            grip_span: r.random_range(0.18..0.33),
            paddle: r.random_bool(0.38),
            glass: if r.random_bool(0.70) {
                SheetGauge::Five
            } else {
                SheetGauge::Four
            },
        }
    }

    fn leaf(
        self,
        a: &mut Assembly,
        o: &IndoorObject,
        m: &Machine,
        p: &Pocket,
        pin: Vec3,
        steel: &str,
    ) {
        let r = p.radius_m;
        let frame = m.porthole_frame(p);
        let mouth = r * self.sight;
        // The rolled annulus has a finished reverse face when the door opens.
        a.part(Surface::Metal, steel).lathe(
            &[
                (r, 0.018),
                (r * 0.972, 0.033),
                (mouth, 0.033),
                (mouth, 0.0155),
                (r * 0.984, 0.0155),
                (r, 0.018),
            ],
            N,
            frame,
        );
        // Both sides of the pressed lens are real surfaces. Backface culling in
        // PBR presents only the entry face from either side of an open door.
        let z = 0.032;
        let t = self.glass.metres();
        let mid = z - self.dish * 0.84;
        let center = z - self.dish;
        let edge = mouth + 0.002;
        a.part(
            Surface::ContainerGlass,
            &format!("{}#finish{}", o.kind.class_name(), self.glass.slot()),
        )
        .lathe(
            &[
                (edge, z),
                (mouth * 0.71, mid),
                (0., center),
                (0., center - t),
                (mouth * 0.71, mid - t),
                (edge, z - t),
                (edge, z),
            ],
            N,
            frame,
        );

        let hand = if m.hinge_right { 1. } else { -1. };
        let at = |x, y, z| frame.translation + Vec3::new(x, y, z);
        for y in [-0.21 * r, 0.21 * r] {
            let bearing = pin + Vec3::Y * y;
            let link = hand * (pin.x.abs() - r * 0.95);
            a.box_part(
                Surface::Metal,
                steel,
                bearing - Vec3::X * link * 0.5,
                Vec3::new(link.abs(), 0.010, 0.010),
                0.,
            );
            a.part(Surface::Metal, steel).lathe(
                &[(0., -0.006), (0.006, -0.006), (0.006, 0.006), (0., 0.006)],
                10,
                Transform::from_translation(bearing),
            );
        }
        let grip_r = r * (0.982 + self.sight) * 0.5;
        let half = self.grip_span * r;
        let x = -hand * (grip_r * grip_r - half * half).sqrt();
        let label = o.kind.class_name();
        if self.paddle {
            // A short overhanging paddle releases the latch at the outer bezel.
            a.box_part(
                Surface::Rubber,
                label,
                at(-hand * grip_r, 0., 0.035),
                Vec3::new(r * 0.104, 1.55 * half, 0.013),
                0.003,
            );
        } else {
            a.part(Surface::Rubber, label).tube(
                &[
                    at(x, -half, 0.031),
                    at(x, -half * 0.84, 0.040),
                    at(-hand * grip_r, 0., 0.040),
                    at(x, half * 0.84, 0.040),
                    at(x, half, 0.031),
                ],
                0.0038,
                8,
            );
        }
    }
}

pub(super) fn install(
    a: &mut Assembly,
    o: &IndoorObject,
    m: &Machine,
    i: usize,
    stock: Stock,
    steel: &str,
) {
    let p = &m.pockets[i];
    let frame = m.porthole_frame(p);
    let seed = o.seed ^ u64::from_le_bytes(*b"LoadHing") ^ (i as u64).rotate_left(37);
    let operates = p.remaining_minutes == 0 && a.motion_selected(MotionKind::Appliance, seed);
    let r = p.radius_m;
    let hand = if m.hinge_right { 1. } else { -1. };
    let pin = frame.translation + Vec3::new(hand * (r + 0.007), 0., 0.024);
    // Only the owner's two bracket bearings and mating boot are fitted
    // contacts. The cabinet, opposite pocket and everything in the aisle
    // still participate in normal continuous collision testing.
    let contact = operates.then(|| format!("contact_laundry_{i}"));
    let seal = contact
        .as_ref()
        .map(|id| format!("{}#{id}", o.kind.class_name()));
    let bracket = contact.as_ref().map(|id| format!("{steel}#{id}"));
    a.part(
        Surface::Rubber,
        seal.as_deref().unwrap_or(o.kind.class_name()),
    )
    .lathe(
        &[
            (r, 0.),
            (r * 0.955, 0.006),
            (r * 0.925, 0.0153),
            (r * 0.86, 0.002),
            (r * 0.785, -0.019),
            (r * 0.798, -0.043),
        ],
        N,
        frame,
    );
    for y in [-0.21 * r, 0.21 * r] {
        let bearing = pin + Vec3::Y * (y - 0.0115);
        let metal = a.part(Surface::Metal, bracket.as_deref().unwrap_or(steel));
        metal.cuboid(
            Vec3::new(0.017, 0.007, 0.025),
            0.,
            Transform::from_translation(bearing - Vec3::Z * 0.012),
        );
        metal.lathe(
            &[
                (0., -0.0045),
                (0.006, -0.0045),
                (0.006, 0.0045),
                (0.0035, 0.0045),
                (0.0035, 0.0185),
                (0., 0.0185),
            ],
            10,
            Transform::from_translation(bearing),
        );
    }
    if operates {
        let mut leaf = Assembly::default();
        stock.leaf(&mut leaf, o, m, p, pin, steel);
        let mut rng = stream(seed, u64::from_le_bytes(*b"LoadStop"));
        let degrees: f32 = if rng.random_bool(0.26) {
            rng.random_range(19.0..55.)
        } else {
            rng.random_range(62.0..112.)
        };
        let mut joint = rigid(
            MotionKind::Appliance,
            seed,
            pin,
            Vec3::Y,
            hand * degrees.to_radians(),
            Vec3::ZERO,
        );
        let (lo, hi) = leaf.bounds();
        joint.hinged_panel = Some(Box::new(HingedPanel {
            source: PanelSource::Laundry(i),
            bounds: (lo - pin, hi - pin),
            handle: None,
        }));
        joint.frame = Transform::from_translation(pin);
        joint.attachment = contact;
        a.articulated(leaf, joint);
    } else {
        stock.leaf(a, o, m, p, pin, steel);
    }
}
