//! Standing/browsing space belongs to placement only. Rays and cameras see the actual millwork.
mod storage_faces;

use super::*;
use crate::scene::procedural_indoor::footprint::{oriented_bounds, Footprint};
use crate::scene::procedural_indoor::objects::services::cart::{library, stock::CartJob};
use crate::scene::procedural_indoor::objects::{kitchen, public::furnishing::lectern};

#[derive(Clone, Copy)]
pub(in crate::scene::procedural_indoor::layout) struct StandingSpace {
    position: Vec3,
    pub size: Vec3,
    yaw: f32,
    pub footprint: Footprint,
}

impl StandingSpace {
    pub fn bounds(self) -> (Vec3, Vec3) {
        oriented_bounds(self.position, self.size, self.yaw)
    }

    fn blocked_by(&self, fixture: &IndoorObject, other: &IndoorObject) -> bool {
        if !other.solid
            || other.support.is_some()
            || other.position.y + other.size.y <= self.position.y + 0.03
            || other.position.y >= self.position.y + self.size.y
        {
            return false;
        }
        if fixture.kind == ObjectKind::ReceptionDesk
            && other.kind == ObjectKind::Chair
            && other.interaction_target == Some(fixture.id)
        {
            let offset = other.position - fixture.position;
            if offset.dot(fixture.transform().rotation * Vec3::Z) < -fixture.size.z * 0.5 {
                return false;
            }
        }
        self.footprint.overlaps(Footprint::object(other), 0.)
    }
}

pub(in crate::scene::procedural_indoor::layout) fn envelope(
    o: &IndoorObject,
) -> Option<StandingSpace> {
    let (side, front, rear) = match o.kind {
        ObjectKind::Lectern if lectern::installed(o) => (
            ((0.70 - o.size.x) * 0.5).max(0.06),
            lectern::standing_depth(o),
            0.,
        ),
        ObjectKind::DrinkingFountain => (0.075, 0.77, 0.),
        ObjectKind::HandwashBasin => (0.08, 0.80, 0.),
        ObjectKind::TrashCan
            if o.variant
                & crate::scene::procedural_indoor::objects::containers::bins::TRAY_SIDE
                != 0 =>
        {
            (0.025, 0.54, 0.)
        }
        _ if kitchen::staff_unit(o) => (0., 0.76, 0.),
        ObjectKind::WaterCooler => (
            0.075,
            crate::scene::procedural_indoor::objects::public::cooler::approach_m(o.seed),
            0.055,
        ),
        ObjectKind::Cabinet | ObjectKind::Bookcase
            if crate::scene::procedural_indoor::objects::storage::wall_unit(o) =>
        {
            // Hinges and drawers need a deeper approach than open shelving.
            let front = if o.kind == ObjectKind::Cabinet {
                0.85
            } else {
                0.64
            };
            (0.025, front, 0.)
        }
        ObjectKind::LibraryStack => {
            let depth =
                crate::scene::procedural_indoor::objects::storage::library_stack::browsing_depth_m(
                    o,
                );
            (0.08, depth, depth)
        }
        ObjectKind::MobileCart
            if CartJob::read(o, library::INTRODUCED) == CartJob::LibraryReturns =>
        {
            // Parked against a wall, staff can still collect and reshelve from
            // the open side. Adjacent fixtures may share this standing space.
            let reach = 0.57 + 0.16 * f32::from((o.seed >> 16) as u8) / 255.;
            if library::staff_faces_positive_z(o) {
                (0.04, reach, 0.035)
            } else {
                (0.04, 0.035, reach)
            }
        }
        ObjectKind::Workbench => (
            0.09,
            0.76 + 0.34 * f32::from((o.seed >> 24) as u16) / f32::from(u16::MAX),
            0.055,
        ),
        ObjectKind::ArtistEasel => (
            0.09,
            crate::scene::procedural_indoor::objects::public::easel::working_clearance(o),
            0.04,
        ),
        ObjectKind::ReceptionDesk => {
            let fraction = |bits: u16| f32::from(bits) / f32::from(u16::MAX);
            (
                0.08,
                0.90 + 0.40 * fraction(o.seed as u16),
                0.87 + 0.26 * fraction((o.seed >> 32) as u16),
            )
        }
        _ => return None,
    };
    Some(with_margins(o, side, front, rear))
}

fn with_margins(o: &IndoorObject, side: f32, front: f32, rear: f32) -> StandingSpace {
    let size = Vec3::new(
        o.size.x + 2. * side,
        o.size.y.max(1.90),
        o.size.z + (front + rear),
    );
    let shift = (front - rear) * 0.5;
    let center = if shift == 0. {
        o.position
    } else {
        o.transform().transform_point(Vec3::Z * shift)
    };
    let center = if let Some(height) =
        crate::scene::procedural_indoor::objects::public::plumbing_mount_height(o)
    {
        center - Vec3::Y * height
    } else {
        center
    };
    StandingSpace {
        position: center,
        size,
        yaw: o.yaw,
        footprint: Footprint::oriented(center.xz(), size.xz(), o.yaw),
    }
}

/// A later aisle or door approach must leave the working face of an installed fixture usable.
pub(in crate::scene::procedural_indoor::layout) fn bounds(o: &IndoorObject) -> (Vec3, Vec3) {
    envelope(o).map_or_else(|| o.bounds(), StandingSpace::bounds)
}

/// The candidate approaches each existing furnishing with the same standing space.
pub(in crate::scene::procedural_indoor::layout) fn blocks_with_approach(
    a: &IndoorObject,
    approach: Option<&StandingSpace>,
    b: &IndoorObject,
) -> bool {
    approach.is_some_and(|space| space.blocked_by(a, b))
        || (a.solid
            && a.support.is_none()
            && envelope(b).is_some_and(|space| space.blocked_by(b, a)))
}

#[cfg(test)]
pub(in crate::scene::procedural_indoor::layout) fn blocks(
    a: &IndoorObject,
    b: &IndoorObject,
) -> bool {
    blocks_with_approach(a, envelope(a).as_ref(), b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::procedural_indoor::objects::audit;

    #[test]
    fn standing_space_matches_the_materialized_approach_for_rotations_and_contacts() {
        for seed in 0..48 {
            for kind in [
                ObjectKind::Workbench,
                ObjectKind::ReceptionDesk,
                ObjectKind::ArtistEasel,
                ObjectKind::HandwashBasin,
                ObjectKind::LibraryStack,
            ] {
                let mut fixture = audit::fixture(kind, seed);
                fixture.yaw = seed as f32 * 0.37;
                fixture.position = Vec3::new(-2.1, 0.49, 3.7);
                let zone = envelope(&fixture).unwrap();
                let legacy = IndoorObject {
                    position: zone.position,
                    size: zone.size,
                    ..fixture.clone()
                };
                assert_eq!(zone.bounds(), legacy.bounds());
                let mut blocker = audit::fixture(ObjectKind::Chair, seed);
                for (offset, supported) in [
                    (Vec3::ZERO, false),
                    (Vec3::Z * 0.4, false),
                    (Vec3::Z * 1.9, false),
                    (Vec3::Y * 2.6, false),
                    (Vec3::Y * -2., false),
                    (Vec3::ZERO, true),
                ] {
                    blocker.position = fixture.transform().transform_point(offset);
                    blocker.support = supported.then_some(fixture.id);
                    let reference = blocker.solid
                        && !supported
                        && blocker.position.y + blocker.size.y > legacy.position.y + 0.03
                        && blocker.position.y < legacy.position.y + legacy.size.y
                        && Footprint::object(&legacy).overlaps(Footprint::object(&blocker), 0.);
                    assert_eq!(
                        blocks_with_approach(&fixture, Some(&zone), &blocker),
                        reference
                    );
                    assert_eq!(blocks_with_approach(&blocker, None, &fixture), reference);
                }
            }
        }
    }
}
