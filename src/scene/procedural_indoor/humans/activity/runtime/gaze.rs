//! Eye movements are optical. Reproject the original anterior charts on the
//! existing skinned eye mesh, without touching geometry or allocating per seek.
use super::*;

struct Fixation {
    at: f32,
    duration: f32,
    angles: Vec2,
}
struct Site {
    index: usize,
    eye: usize,
    point: Vec3,
    uv: Vec2,
}
/// Actor-local work point. A desk target can hold attention while the
/// wrists move. A hand target is reliable only with stationary wrists.
struct WorkPoint {
    kind: facial::WorkFocus,
    midpoint: Vec3,
    point: Vec3,
}

pub(super) struct Gaze {
    work: Option<WorkPoint>,
    work_focus: bool,
    seconds: f32,
    ongoing: bool,
    lead_seconds: f32,
    rest: Vec3,
    rest_angles: Vec2,
    rest_axes: [[Vec3; 2]; 2],
    offsets: [Vec3; 2],
    anchors: Vec<Fixation>,
    sites: Vec<Site>,
    #[cfg(test)]
    pub(super) held: bool,
}

fn angles(v: Vec3) -> Vec2 {
    Vec2::new(v.x.atan2(-v.z), v.y.atan2(v.xz().length()))
}

impl Gaze {
    pub(super) fn fit(
        body: &HumanAssembly,
        clock: FacialMotion,
        take: Option<&facial::Timeline>,
        fixed_wrists: bool,
    ) -> Option<Self> {
        let rig = body.facial_rig.as_ref()?;
        if !rig.attention() || !clock.valid() {
            return None;
        }
        let (optics, rest) = rig.optics?;
        let geo = body.parts.get(&HumanSurface::Eye)?;
        let center = (rig.eyes[0] + rig.eyes[1]) * 0.5;
        let inverse = rig.head.inverse();
        let offsets = rig.eyes.map(|origin| inverse * (origin - center));
        let scale = if optics.metric_iris { 1. } else { rig.scale };
        let units =
            (2. * eyes::CHART_EXTENT * optics.iris_radius_m.clamp(0.004, 0.007) * scale).recip();
        let sites = geo
            .positions
            .iter()
            .zip(&geo.uvs)
            .enumerate()
            .filter_map(|(index, (&p, &uv))| {
                // Posterior faces always sample a fixed patch of sclera.
                if uv == [0., 0.] {
                    return None;
                }
                let p = Vec3::from(p);
                let eye =
                    usize::from(p.distance_squared(rig.eyes[1]) < p.distance_squared(rig.eyes[0]));
                let point = (inverse * (p - rig.eyes[eye])) * units;
                Some(Site {
                    index,
                    eye,
                    point,
                    uv: uv.into(),
                })
            })
            .collect::<Vec<_>>();
        if sites.is_empty() {
            return None;
        }
        let mut rng = stream(clock.seed, u64::from_le_bytes(*b"EyeShift"));
        let mut anchors = Vec::new();
        let seconds = take.map_or(clock.seconds, facial::Timeline::seconds);
        let ongoing = take.is_some() || rig.ongoing_attention();
        let lead = if ongoing {
            facial::pre_roll(clock.seed)
        } else {
            0.
        };
        let mut at = rng.random_range(0.13..0.46) - lead;
        let pace = rng.random_range(0.77..1.31) * if clock.speaking { 0.84 } else { 1. };
        let span = if rig.work_focus.is_some() {
            0.055
        } else {
            0.14
        };
        while at < seconds {
            let angles = if rng.random_bool(0.24) {
                Vec2::ZERO
            } else {
                Vec2::new(rng.random_range(-1.0..1.0), rng.random_range(-0.52..0.43)) * span
            };
            anchors.push(Fixation {
                at,
                duration: rng.random_range(0.075..0.15),
                angles,
            });
            at += pace * rng.random_range(0.52..1.65);
        }
        let work = rig
            .work_focus
            .filter(|kind| {
                ongoing
                    && match kind {
                        facial::WorkFocus::Hands => fixed_wrists && take.is_none(),
                        facial::WorkFocus::Display | facial::WorkFocus::Page => take.is_some(),
                    }
            })
            .map(|kind| WorkPoint {
                kind,
                midpoint: center,
                point: center + rig.head * rest,
            });
        Some(Self {
            work,
            work_focus: rig.work_focus.is_some(),
            seconds,
            ongoing,
            lead_seconds: if ongoing {
                // Independent of the number of fixations in a longer take.
                stream(clock.seed, u64::from_le_bytes(*b"EyesLead")).random_range(0.10..0.18)
            } else {
                rng.random_range(0.10..0.18)
            },
            rest,
            rest_angles: angles(rest),
            rest_axes: [0, 1].map(|i| eyes::basis((rest - offsets[i]).normalize(), i)),
            offsets,
            anchors,
            sites,
            #[cfg(test)]
            held: false,
        })
    }

    fn target(
        &self,
        clip: &Clip,
        progress: f32,
        frame: &pose::Frame,
        station: Option<&SupportedActivity>,
    ) -> Vec3 {
        #[cfg(test)]
        if self.held {
            return self.rest;
        }
        let t = progress * self.seconds;
        // Legacy loops return to bind. Independent fixations can span a seam.
        let weight = if self.ongoing {
            1.
        } else {
            eyes::smoothstep(0., 0.22, t.min(self.seconds - t))
        };
        if weight == 0. {
            return self.rest;
        }
        let i = self.anchors.partition_point(|f| f.at <= t);
        let mut shift = Vec2::ZERO;
        if i != 0 {
            let current = &self.anchors[i - 1];
            let last = if i > 1 {
                self.anchors[i - 2].angles
            } else {
                Vec2::ZERO
            };
            shift = last.lerp(
                current.angles,
                eyes::smoothstep(0., current.duration, t - current.at),
            );
        }
        // Look slightly ahead of an admitted head turn. Keep close work focused
        // on the saved target and constrain all offsets in the moving head frame.
        let future = (progress + self.lead_seconds / self.seconds).min(1.);
        let ahead = clip.head_at(station.map_or(future, |a| a.phase(future) / TAU));
        let lead = angles(frame.head.inverse() * (ahead * Vec3::NEG_Z));
        let distance = self.rest.length();
        let near = self.work_focus;
        shift += lead * if near { 0.24 } else { 0.70 };
        let offset = shift.clamp_length_max(if near { 0.074 } else { 0.18 }) * weight;
        let (aim, distance) = if let Some(work) = &self.work {
            let eyes = frame.bones[4].transform_point3(work.midpoint);
            let target = frame.head.inverse() * (work.point - eyes);
            // Limit counter-rotation on large glances. Preserve the separate
            // saccade offsets and both eyes' convergence at the new distance.
            let rest = self.rest_angles;
            let delta = angles(target) - rest;
            let range = target.length().clamp(0.30, (distance + 0.1).max(1.2));
            match work.kind {
                facial::WorkFocus::Hands => (rest + delta.clamp_length_max(0.22), range),
                facial::WorkFocus::Display | facial::WorkFocus::Page => {
                    // Follow the original target through a small nod. Release
                    // fixation smoothly for a deliberate look down or away.
                    let gain = 0.9 * (1. - eyes::smoothstep(0.095, 0.29, delta.length()));
                    (rest + delta * gain, distance + (range - distance) * gain)
                }
            }
        } else {
            if offset.length_squared() < 1e-12 {
                return self.rest;
            }
            (self.rest_angles, distance)
        };
        let a = (aim + offset).clamp(Vec2::new(-0.40, -0.52), Vec2::new(0.40, 0.24));
        let (sy, cy) = a.x.sin_cos();
        let (sp, cp) = a.y.sin_cos();
        Vec3::new(sy * cp, sp, -cy * cp) * distance
    }

    pub(super) fn apply(
        &self,
        mesh: &mut Mesh,
        clip: &Clip,
        progress: f32,
        frame: &pose::Frame,
        station: Option<&SupportedActivity>,
    ) {
        let Some(bevy::mesh::VertexAttributeValues::Float32x2(uvs)) =
            mesh.attribute_mut(Mesh::ATTRIBUTE_UV_0)
        else {
            return;
        };
        let target = self.target(clip, progress, frame, station);
        // One common metric target, two converging optical axes. Deltas are
        // always relative to the original UVs, never the previous exposure.
        let deltas = [0, 1].map(|i| {
            let [u, v] = self.rest_axes[i];
            let [x, y] = eyes::basis((target - self.offsets[i]).normalize(), i);
            [x - u, y - v]
        });
        for s in &self.sites {
            let [u, v] = deltas[s.eye];
            uvs[s.index] = (s.uv + Vec2::new(s.point.dot(u), s.point.dot(v))).to_array();
        }
    }
}

#[cfg(test)]
mod tests;
