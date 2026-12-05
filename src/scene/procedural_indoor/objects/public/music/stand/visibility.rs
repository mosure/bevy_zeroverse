//! Low-cost camera proposal geometry for the gaps above a tripod, the reading
//! desk and the pages on it. Exported annotations use the full optical mesh.
use super::*;

impl Stand {
    pub(crate) fn sight_boxes(
        self,
        o: &IndoorObject,
        mut emit: impl FnMut(Transform, Vec3, &'static str),
    ) {
        let tf = self.desk_transform();
        let w = o.size.x - 0.008;
        let h = self.desk_height_m;
        let mut rod = |a: Vec3, b: Vec3, r: f32| {
            let d = b - a;
            if let Some(axis) = d.try_normalize() {
                emit(
                    Transform::from_translation((a + b) * 0.5)
                        .with_rotation(Quat::from_rotation_arc(Vec3::Y, axis)),
                    Vec3::new(r, d.length() * 0.5, r),
                    LABEL,
                );
            }
        };
        self.frame_rods(
            o,
            tf.transform_point(Vec3::new(0., h * 0.43, -0.009)),
            &mut rod,
        );
        if self.open_frame {
            self.wires(w, tf, &mut rod);
        }
        let mut face = |center: Vec3, half: Vec3, label| {
            emit(
                Transform::from_translation(tf.transform_point(center)).with_rotation(tf.rotation),
                half,
                label,
            )
        };
        face(
            Vec3::Z * (self.lip_depth_m * 0.5 - 0.003),
            Vec3::new(w * 0.5, 0.006, self.lip_depth_m * 0.5),
            LABEL,
        );
        if let Some(p) = self.punches {
            let pitch = p.pitch(w, h);
            // Continuous webs bound an opening around each punch. A small
            // circular corner is omitted by the proposal approximation.
            for (axis, n, span, radius) in [
                (0, p.columns, w, p.half_opening_m.x),
                (1, p.rows, h, p.half_opening_m.y),
            ] {
                for i in 0..=n {
                    let at = i as f32 * pitch[axis];
                    let a = (at - pitch[axis] * 0.5 + radius).max(0.);
                    let b = (at + pitch[axis] * 0.5 - radius).min(span);
                    let mut center = Vec3::new(0., h * 0.5, 0.);
                    center[axis] = (a + b) * 0.5 - if axis == 0 { w * 0.5 } else { 0. };
                    let mut half = Vec3::new(w * 0.5, h * 0.5, p.gauge_m * 0.5);
                    half[axis] = (b - a) * 0.5;
                    face(center, half, LABEL);
                }
            }
        } else if !self.open_frame {
            face(
                Vec3::Y * (h * 0.5),
                Vec3::new(w * 0.5, h * 0.5, 0.0055),
                LABEL,
            );
        }
        if let Some(p) = self.pages {
            let left = p.bearing_x_m - p.wings_m[0];
            let right = p.bearing_x_m + p.wings_m[1];
            face(
                Vec3::new(
                    (left + right) * 0.5,
                    pages::LEDGE_Y + p.height_m * 0.5,
                    p.bearing_z_m + p.caliper_m,
                ),
                Vec3::new((right - left) * 0.5, p.height_m * 0.5, p.caliper_m * 0.5),
                "paper",
            );
        }
    }
}
