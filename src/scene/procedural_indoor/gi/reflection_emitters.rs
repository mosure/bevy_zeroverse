//! Trace the actual luminaire apertures into static reflection maps. Emissive
//! faces remain excluded from diffuse transport to avoid counting lights twice.
use super::*;
use crate::scene::procedural_indoor::photometry::source_color;
use crate::scene::procedural_indoor::{layout::ObjectKind, photometry};

pub(crate) struct ReflectionEmitters {
    triangles: Vec<Triangle>,
    nodes: Vec<Node>,
    emission: Vec<Vec3>,
}

impl ReflectionEmitters {
    pub(crate) fn new(scene: &IndoorManifest) -> Self {
        let mut triangles = Vec::new();
        let mut emission = Vec::new();
        let positions = architecture::fixture_positions(scene);
        for (i, position) in positions.iter().copied().enumerate() {
            let (area, aperture) = architecture::fixtures::reflection_aperture(scene, position);
            let (color, lumens) = architecture::fixture_photometry_at(scene, i, &positions);
            let luminance = lumens / (PI * area)
                * super::super::motion::LightSource::Ceiling(i).baked_multiplier(scene);
            let color = linear(source_color(scene, color));
            emission.push(color * luminance);
            append_face_triangles(&mut triangles, &aperture, i, None);
        }
        for o in scene.objects.iter().filter(|o| {
            o.kind == ObjectKind::DeskLamp
                || objects::standing_lamp::path::applies(o)
                || (o.kind == ObjectKind::WallSconce
                    && scene.generator_version >= objects::equipment::sconce::FITTED)
                || (scene.generator_version >= photometry::TASK_APERTURES
                    && matches!(
                        o.kind,
                        ObjectKind::ExtractionHood | ObjectKind::CeilingPendant
                    ))
        }) {
            if !photometry::stationary_source(scene, o) {
                continue;
            }
            let (aperture, area, power) = if o.kind == ObjectKind::ExtractionHood {
                let deck = objects::public::service::hood::FilterDeck::installed(o);
                let power = deck.power(scene, o);
                if power.lumens == 0. {
                    continue;
                }
                (deck.reflection_aperture(), deck.emitting_area_m2(), power)
            } else {
                let power = photometry::lamp(scene, o);
                if power.lumens == 0. {
                    continue;
                }
                let (aperture, area) = if objects::standing_lamp::path::applies(o) {
                    let head = objects::standing_lamp::path::Head::sample(o);
                    let mut aperture = super::super::geometry::Geometry::default();
                    head.lens(&mut aperture);
                    (aperture, head.area())
                } else if o.kind == ObjectKind::CeilingPendant {
                    let lens = objects::equipment::pendant::parameters(o).lens;
                    let mut aperture = super::super::geometry::Geometry::default();
                    lens.write_aperture(&mut aperture);
                    (aperture, lens.emitting_area_m2())
                } else if o.kind == ObjectKind::WallSconce {
                    let head = objects::equipment::sconce::parameters(o);
                    let mut aperture = super::super::geometry::Geometry::default();
                    head.write_aperture(&mut aperture);
                    (aperture, head.emitting_area_m2())
                } else {
                    objects::accessories::lamps::reflection_aperture(o)
                };
                (aperture, area, power)
            };
            let c = photometry::lamp_emission(scene, power, area);
            append_face_triangles(
                &mut triangles,
                &aperture,
                emission.len(),
                Some(o.transform()),
            );
            emission.push(
                Vec3::new(c.red, c.green, c.blue)
                    * super::super::motion::LightSource::Object(o.id).baked_multiplier(scene),
            );
        }
        objects::equipment::signals::strings::reflection_apertures(scene, |geometry, tf, c| {
            append_face_triangles(&mut triangles, geometry, emission.len(), Some(tf));
            emission.push(Vec3::new(c.red, c.green, c.blue));
        });
        let nodes = bvh::build_probe_tree(&mut triangles);
        Self {
            triangles,
            nodes,
            emission,
        }
    }

    /// The opaque scene's nearest hit is the limit, so housings, louvers and
    /// room geometry still occlude emission. Holes and gaps remain unlit.
    pub(crate) fn radiance(&self, origin: Vec3, direction: Vec3, limit: f32) -> Option<Vec3> {
        let (index, _, _) = trace_triangles::<true>(
            &self.triangles,
            &self.nodes,
            origin,
            direction,
            limit,
            false,
        )?;
        Some(self.emission[self.triangles[index].material])
    }
}

fn append_face_triangles(
    out: &mut Vec<Triangle>,
    g: &super::super::geometry::Geometry,
    material: usize,
    tf: Option<Transform>,
) {
    let point = |i: u32| {
        let p = Vec3::from_array(g.positions[i as usize]);
        tf.map_or(p, |t| t.transform_point(p))
    };
    for &[a, b, c] in g.indices.as_chunks::<3>().0 {
        let a = point(a);
        let ab = point(b) - a;
        let ac = point(c) - a;
        out.push(Triangle {
            a,
            ab,
            ac,
            normal: ab.cross(ac),
            uv: [Vec2::ZERO; 3],
            material,
        });
    }
}

#[cfg(test)]
mod tests;
