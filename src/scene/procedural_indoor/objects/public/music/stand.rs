//! Player-facing music desks and their supported scores.
use super::*;
use crate::scene::procedural_indoor::geometry::Geometry;
mod legacy;
mod pages;
mod punching;
#[cfg(test)]
mod tests;
mod visibility;
pub use pages::ScorePages;
pub use punching::Punches;
pub(crate) const VERSION: u32 = 340;
const LABEL: &str = "music_stand";

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Stand {
    pub folding: bool,
    pub open_frame: bool,
    pub tilt_radians: f32,
    pub desk_height_m: f32,
    pub lip_height_m: f32,
    pub lip_depth_m: f32,
    pub foot_rotation: f32,
    pub desk_finish: Surface,
    pub score_slot: Option<usize>,
    pub spread: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub punches: Option<Punches>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pages: Option<ScorePages>,
}

impl Stand {
    pub fn sample(o: &IndoorObject) -> Self {
        Self::at_version(o, super::super::super::super::layout::GENERATOR_VERSION)
    }

    pub(crate) fn at_version(o: &IndoorObject, version: u32) -> Self {
        let mut frame = stream(
            o.finish_seed.unwrap_or(o.seed),
            u64::from_le_bytes(*b"MuscLine"),
        );
        let mut r = stream(o.seed, u64::from_le_bytes(*b"MuscDesk"));
        let folding = frame.random_bool(0.50);
        let open_frame = folding && frame.random_bool(0.82);
        let tilt: f32 = r.random_range(0.15..0.53);
        let height = (o.size.x * r.random_range(0.54..0.72)).min(0.35);
        let mut stand = Self {
            folding,
            open_frame,
            tilt_radians: tilt,
            desk_height_m: height,
            lip_height_m: o.size.y - height * tilt.cos() - 0.006,
            lip_depth_m: r.random_range(0.037..0.063),
            foot_rotation: r.random_range(0.0..std::f32::consts::TAU),
            desk_finish: if !open_frame && frame.random_bool(0.24) {
                Surface::Wood
            } else {
                Surface::Metal
            },
            score_slot: r.random_bool(0.79).then(|| score::slot(o.seed)),
            spread: r.random_bool(0.64),
            punches: None,
            pages: None,
        };
        if version >= VERSION && o.size.x > 0.20 && height > 0.09 {
            if !open_frame && stand.desk_finish == Surface::Metal && frame.random_bool(0.68) {
                stand.punches = Some(Punches::fit(o, &stand, &mut frame));
            }
            stand.pages = stand.score_slot.map(|_| ScorePages::fit(o, &stand));
        }
        stand
    }

    pub(crate) fn desk_transform(&self) -> Transform {
        Transform::from_xyz(
            0.,
            self.lip_height_m,
            self.desk_height_m * 0.43 * self.tilt_radians.sin() + 0.009,
        )
        .with_rotation(Quat::from_rotation_x(-self.tilt_radians))
    }

    fn frame_rods(&self, o: &IndoorObject, pivot: Vec3, mut rod: impl FnMut(Vec3, Vec3, f32)) {
        let joint = Vec3::new(0., pivot.y - 0.03, 0.);
        let collar = self.lip_height_m * 0.62;
        rod(Vec3::Y * 0.081, Vec3::Y * collar, 0.014);
        rod(Vec3::Y * collar, joint, 0.009);
        rod(joint, pivot, 0.012);
        rod(
            Vec3::Y * (collar - 0.012),
            Vec3::Y * (collar + 0.014),
            0.018,
        );
        for k in 0..3 {
            let angle = self.foot_rotation + k as f32 * std::f32::consts::TAU / 3.;
            let dir = Vec3::new(angle.cos(), 0., angle.sin());
            let foot = dir * (0.48 * o.size.x.min(o.size.z) - 0.013) + Vec3::Y * 0.012;
            let knee = foot * 0.58 + Vec3::Y * 0.052;
            if self.folding {
                rod(Vec3::Y * 0.25, foot, 0.009);
                rod(Vec3::Y * 0.09, foot * 0.68 + Vec3::Y * 0.077, 0.005);
            } else {
                rod(Vec3::Y * 0.085, knee, 0.012);
                rod(knee, foot, 0.010);
            }
        }
    }

    fn wires(&self, w: f32, tf: Transform, mut rod: impl FnMut(Vec3, Vec3, f32)) {
        let h = self.desk_height_m;
        let at = |x, y, z| tf.translation + tf.rotation * Vec3::new(x, y, z);
        for side in [-1., 1.] {
            rod(at(0., 0.016, 0.), at(side * w * 0.48, h, 0.), 0.005);
            rod(
                at(side * w * 0.48, h, 0.),
                at(side * w * 0.48, 0., 0.),
                0.005,
            );
            rod(at(side * w * 0.48, h, 0.), at(0., h * 0.43, 0.), 0.004);
        }
        rod(at(0., 0., 0.), at(0., h - 0.006, 0.), 0.007);
    }
}

pub(in super::super) fn build(a: &mut Assembly, o: &IndoorObject, version: u32) {
    let s = Stand::at_version(o, version);
    let tf = s.desk_transform();
    let rotation = tf.rotation;
    let h = s.desk_height_m;
    let w = o.size.x - 0.008;
    let at = |x, y, z| tf.translation + rotation * Vec3::new(x, y, z);
    let pivot = at(0., h * 0.43, -0.009);
    let finish = s
        .punches
        .map(|p| format!("{LABEL}#finish{}", p.finish_slot));
    let metal_label = finish.as_deref().unwrap_or(LABEL);
    let metal = a.part(Surface::Metal, metal_label);
    s.frame_rods(o, pivot, |p, q, r| metal.rod(p, q, r));
    let pads = a.part(Surface::Rubber, LABEL);
    for k in 0..3 {
        let angle = s.foot_rotation + k as f32 * std::f32::consts::TAU / 3.;
        let foot =
            Vec3::new(angle.cos(), 0., angle.sin()) * (0.48 * o.size.x.min(o.size.z) - 0.013);
        pads.cuboid(
            Vec3::new(0.033, 0.018, 0.021),
            0.004,
            Transform::from_translation(foot + Vec3::Y * 0.009)
                .with_rotation(Quat::from_rotation_y(-angle)),
        );
    }
    let desk = a.part(s.desk_finish, metal_label);
    if s.open_frame {
        s.wires(w, tf, |p, q, r| desk.rod(p, q, r));
    } else if let Some(holes) = s.punches {
        holes.build(desk, w, h, tf);
        // Swivel saddle bears on the uninterrupted centre web of the thin sheet.
        let back = -holes.gauge_m * 0.5;
        desk.cuboid(
            Vec3::new(0.030, 0.044, back + 0.014),
            0.0015,
            Transform::from_translation(at(0., h * 0.43, (back - 0.014) * 0.5))
                .with_rotation(rotation),
        );
    } else {
        desk.cuboid(
            Vec3::new(w, h, 0.011),
            0.003,
            Transform::from_translation(at(0., h * 0.5, 0.)).with_rotation(rotation),
        );
    }
    desk.cuboid(
        Vec3::new(w, 0.012, s.lip_depth_m),
        0.003,
        Transform::from_translation(at(0., 0., s.lip_depth_m * 0.5 - 0.003))
            .with_rotation(rotation),
    );
    if let Some(slot) = s.score_slot {
        let paper = a.part(
            Surface::PrintedPaper,
            &format!("paper#finish{slot}#uv_local"),
        );
        if let Some(pages) = s.pages {
            pages.build(paper, tf);
        } else {
            legacy::flat_score(paper, s, w, h, tf);
        }
    }
}
