//! Rigid drive components share the operator's phase and remain in station-local space.
use super::*;
use crate::scene::procedural_indoor::{layout::IndoorObject, objects::public::cardio};

#[derive(Component)]
pub(crate) struct DrivePart {
    activity: SupportedActivity,
    drive: Drive,
}
enum Drive {
    Rotor {
        pivot: Vec3,
        ratio: f32,
    },
    Pedal {
        radius: Vec3,
    },
    Belt {
        top: Transform,
        length: f32,
        step_m: f32,
    },
}
impl DrivePart {
    pub fn new(scene: &IndoorManifest, o: &IndoorObject, label: &str) -> Option<Self> {
        let (_, tag) = label.split_once("#drive_")?;
        let a = scene
            .supported_activities
            .iter()
            .find(|a| a.support_id == o.id)?;
        let drive = match cardio::installed(o, scene.generator_version) {
            cardio::Equipment::Cycle(fit) => {
                let crank = fit.crank(o.size);
                match tag {
                    "crank" => Drive::Rotor {
                        pivot: crank,
                        ratio: 1.,
                    },
                    "wheel" => Drive::Rotor {
                        pivot: fit.wheel(o.size),
                        ratio: 3.,
                    },
                    "pedal_l" | "pedal_r" => Drive::Pedal {
                        radius: fit.pedal_end(o.size, if tag == "pedal_l" { 1. } else { -1. })
                            - crank,
                    },
                    _ => return None,
                }
            }
            cardio::Equipment::Treadmill(fit) if tag == "belt" => {
                let (top, size) = fit.belt(o.size);
                let h = scene.humans.iter().find(|h| h.id == a.actor_id)?;
                Drive::Belt {
                    top,
                    length: size.y,
                    step_m: (h.joints[15].z - h.joints[19].z).abs(),
                }
            }
            _ => return None,
        };
        Some(Self {
            activity: a.clone(),
            drive,
        })
    }
    pub(super) fn transform(&self, t: f32) -> Transform {
        match self.drive {
            Drive::Rotor { pivot, ratio } => {
                let angle = self.activity.crank_angle(self.activity.phase(t));
                let q = Quat::from_rotation_x(angle * ratio);
                Transform::from_translation(pivot - q * pivot).with_rotation(q)
            }
            Drive::Pedal { radius } => {
                let angle = self.activity.crank_angle(self.activity.phase(t));
                Transform::from_translation(Quat::from_rotation_x(angle) * radius - radius)
            }
            Drive::Belt {
                top,
                length,
                step_m,
            } => {
                // The stance shoe and belt advance one step length per half-cycle.
                let distance = self.activity.drive_cycles(t) * 2. * step_m;
                let pose = belt_seam(length, distance);
                // Conjugate the splice pose about the installed belt's rigid frame.
                // Both operations rotate about the roller's X axis.
                Transform::from_translation(
                    top.rotation * pose.translation + top.translation
                        - pose.rotation * top.translation,
                )
                .with_rotation(pose.rotation)
            }
        }
    }
}
/// Welded splice travels over the top run, both tangent rollers and the return.
fn belt_seam(length: f32, distance: f32) -> Transform {
    let r = cardio::BELT_ROLLER_RADIUS;
    let arc = PI * r;
    let x = (distance + length * 0.5).rem_euclid(2. * (length + arc));
    let (y, z, angle) = if x <= length {
        (0., length * 0.5 - x, 0.)
    } else if x <= length + arc {
        let a = (x - length) / r;
        (r * (a.cos() - 1.), -length * 0.5 - r * a.sin(), -a)
    } else if x <= 2. * length + arc {
        (-2. * r, x - 1.5 * length - arc, -PI)
    } else {
        let a = (x - 2. * length - arc) / r;
        (-r * (1. + a.cos()), length * 0.5 + r * a.sin(), -PI - a)
    };
    Transform::from_xyz(0., y, z).with_rotation(Quat::from_rotation_x(angle))
}
