//! Fit access points to useful interior bays and aim passive surveillance housings
//! into public space. The placement streams are independent of the optical rig.
use super::*;
use crate::scene::procedural_indoor::{
    architecture::ceiling::{highest_floor, CeilingGrid},
    objects::equipment::ceiling_device::{self, Stock},
    program::court::clear_height_at,
};

pub(super) fn support(scene: &IndoorManifest, center: Vec2, size: Vec3) -> Option<f32> {
    let radius = ceiling_device::mount_radius(size);
    suspended::ceiling_sleeve_support(scene, center, radius, size.y * 0.15)
}

pub(super) fn mounted(scene: &IndoorManifest, o: &IndoorObject) -> bool {
    let p = o.position.xz();
    let (lo, hi) = o.bounds();
    let region = scene.primary_region();
    if scene.layout == IndoorLayout::Courtyard
        || (o.kind == ObjectKind::SecurityCamera && scene.layout == IndoorLayout::LockerRoom)
        || ![
            lo.xz(),
            hi.xz(),
            Vec2::new(lo.x, hi.z),
            Vec2::new(hi.x, lo.z),
        ]
        .into_iter()
        .all(|v| region.contains_projection(v, 0.16))
        || lo.y < highest_floor(scene, lo.xz(), hi.xz()) + 2.35
        || clear_height_at(scene, lo.xz(), hi.xz()).is_some_and(|height| lo.y < height)
        || !support(scene, p, o.size).is_some_and(|h| (hi.y - h).abs() < 0.0005)
    {
        return false;
    }
    // Only the straight fixing sleeve can enter a pitched soffit. On a grid,
    // reserve the entire device on one tile, including diagonal case corners.
    let ceiling = if let Some(grid) = CeilingGrid::for_scene(scene) {
        let Some(roof) = grid.fixture_support(scene, p, o.size.xz().length() * 0.5) else {
            return false;
        };
        roof
    } else {
        scene.minimum_ceiling_height(lo.xz(), hi.xz())
    };
    hi.y - 0.15 * o.size.y <= ceiling
}

fn frequencies(layout: IndoorLayout) -> (f64, f64) {
    use IndoorLayout::*;
    match layout {
        Courtyard => (0., 0.),
        LockerRoom => (0., 0.18),
        GroceryStore | ClothingStore | ElevatorLanding | Reception | Hallway | StairHall
        | Showroom | Gallery | Laundromat => (0.76, 0.49),
        OpenOffice | Conference | Coworking | Classroom | LectureHall | Training | Library => {
            (0.21, 0.76)
        }
        Kitchenette | Kitchen | Breakroom | YogaStudio => (0.12, 0.26),
        _ => (0.40, 0.49),
    }
}

impl IndoorManifest {
    pub(in crate::scene::procedural_indoor::layout) fn furnish_ceiling_devices(
        &mut self,
        structure: &PlacementStructure,
    ) {
        if self.generator_version < ceiling_device::VERSION
            || self.layout == IndoorLayout::Courtyard
        {
            return;
        }
        let (camera, wifi) = frequencies(self.layout);
        let (lo, hi) = self.primary_room_bounds();
        let extent = hi - lo;
        let area = extent.element_product();
        for (kind, frequency, domain) in [
            (ObjectKind::SecurityCamera, camera, *b"CCTVsite"),
            (ObjectKind::WirelessAccessPoint, wifi, *b"WiFiSite"),
        ] {
            let mut r = stream(self.seed, u64::from_le_bytes(domain));
            if !r.random_bool(frequency) {
                continue;
            }
            let cctv = kind == ObjectKind::SecurityCamera;
            let pair = area > if cctv { 95. } else { 155. }
                && r.random_bool(if cctv { 0.43 } else { 0.30 });
            let mut first: Option<usize> = None;
            for _ in 0..=u8::from(pair) {
                let mut o = self.candidate(kind, Vec3::ZERO, Vec3::ONE, 0., &mut r);
                if let Some(id) = first.filter(|_| r.random_bool(0.78)) {
                    let mate = &self.objects[id];
                    o.seed = mate.seed;
                    o.finish_seed = mate.finish_seed;
                }
                let stock = Stock::sample(kind, o.seed);
                stock.apply(&mut o);
                for _ in 0..16 {
                    let mut uv = Vec2::new(r.random_range(0.13..0.87), r.random_range(0.13..0.87));
                    if cctv {
                        let axis = usize::from(r.random_bool(0.5));
                        let inset = r.random_range(0.065..0.22);
                        uv[axis] = if r.random_bool(0.5) {
                            inset
                        } else {
                            1. - inset
                        };
                    }
                    let at = lo + extent * uv;
                    if first.is_some_and(|id| {
                        self.objects[id].position.xz().distance(at)
                            < (area.sqrt() * 0.40).clamp(3., 9.)
                    }) {
                        continue;
                    }
                    let Some(top) = support(self, at, o.size) else {
                        continue;
                    };
                    o.position = Vec3::new(at.x, top - o.size.y, at.y);
                    o.yaw = if cctv {
                        let toward = lo
                            + extent
                                * Vec2::new(r.random_range(0.33..0.67), r.random_range(0.33..0.67))
                            - at;
                        toward.x.atan2(toward.y)
                    } else {
                        r.random_range(-PI..PI)
                    };
                    let obstacles = structure.get_or_init(|| self.camera_obstacles());
                    if !mounted_clear_against(self, &o, obstacles) {
                        continue;
                    }
                    if cctv {
                        let center = o.position + Vec3::Y * (o.size.y * 0.40);
                        let end = center + o.transform().rotation * stock.forward() * 1.20;
                        // Keep the nearest part of the physical lens's sightline open.
                        if obstacles
                            .iter()
                            .copied()
                            .chain(self.objects.iter().map(IndoorObject::bounds))
                            .any(|(a, b)| segment_hits_box(center, end, a, b))
                            || self.objects.iter().any(|p| {
                                p.kind == ObjectKind::FittingRoom && {
                                    let (a, b) = p.bounds();
                                    at.cmpge(a.xz()).all() && at.cmple(b.xz()).all()
                                }
                            })
                        {
                            continue;
                        }
                    }
                    if pair && first.is_none() {
                        first = Some(o.id);
                    }
                    self.objects.push(o);
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
