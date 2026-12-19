//! Shaped, closed back shells and mechanically connected open-back constructions.
use super::*;
use crate::scene::procedural_indoor::geometry::ChairBackGrid;
mod panels;
mod slats;
#[cfg(test)]
mod tests;
pub(super) use panels::build as panel_back;

pub(super) const FITTED_FRAME_VERSION: u32 = 355;

pub(super) struct Joints {
    pub(super) feet: [Vec3; 2],
    /// Upper rim points, ordered left to right, for an optional head restraint.
    pub(super) crown: [Vec3; 2],
}

pub(super) fn shell(
    g: &mut super::super::Geometry,
    p: &ChairProgram,
    width: f32,
    height: f32,
    profile: [f32; 6],
    tf: Transform,
) -> ChairBackGrid {
    let first = g.positions.len();
    let grid = g.chair_back_grid(width, height, profile, Transform::IDENTITY);
    for i in first..g.positions.len() {
        let v = Vec3::from_array(g.positions[i]);
        let t = (v.y / height).clamp(0., 1.);
        let x = v.x / (width * 0.5);
        let wave = (PI * t).sin();
        let f = 1. - p.back_waist * wave * wave;
        let active = if v.y > 0. && v.y < height { 1. } else { 0. };
        let dx_dy = -v.x * p.back_waist * PI * (2. * PI * t).sin() / height * active;
        let dy_dx = -p.crest_rounding * height * 4. * x.powi(3) / (width * 0.5) * t.powi(4);
        let dy_dy = 1. - 4. * p.crest_rounding * x.powi(4) * t.powi(3) * active;
        let det = f * dy_dy - dx_dy * dy_dx;
        let n = Vec3::from_array(g.normals[i]);
        // Inverse-transpose of the deformation Jacobian, including closed rims.
        let n = Vec3::new(
            (dy_dy * n.x - dy_dx * n.y) / det,
            (-dx_dy * n.x + f * n.y) / det,
            n.z,
        )
        .normalize();
        let shaped = Vec3::new(
            v.x * f,
            v.y - p.crest_rounding * height * x.powi(4) * t.powi(4),
            v.z,
        );
        g.positions[i] = tf.transform_point(shaped).to_array();
        g.normals[i] = (tf.rotation * n).to_array();
    }
    grid
}

/// Install the complete upper back and its connection to the seat pan in
/// chair-local coordinates. The same pieces move with the swivelling seat.
pub(super) struct Backrest {
    pub(super) size: Vec2,
    pub(super) pose: Transform,
}

impl Backrest {
    pub(super) fn install(
        self,
        a: &mut Assembly,
        o: &IndoorObject,
        program: &ChairProgram,
        version: u32,
        pan: Vec2,
        pan_bottom: f32,
    ) {
        let back = self.pose;
        let Vec2 { x: width, y: depth } = pan;
        let Vec2 {
            x: back_width,
            y: back_height,
        } = self.size;
        let label = "chair";
        let frame = program.frame_surface;
        let seat = program.seat_height_m;
        let back_mount = program.back_mount(o, version);
        let fitted = version >= FITTED_FRAME_VERSION;
        let joints = if let Some(stock) = program.tension_back(o, version) {
            tension::build(a, program, Vec2::new(back_width, back_height), back, stock)
        } else if program.back_construction == 1 {
            self.spindles(a, program, fitted, back_mount.is_some())
        } else if program.back_construction >= 3 {
            panel_back(a, program, back_width, back_height, back, version)
        } else {
            self.solid(a, program, fitted)
        };

        if program.headrest {
            upper::headrest(
                a,
                program,
                width,
                back_height,
                back,
                fitted.then_some(joints.crown),
            );
        }
        if program.formed_seat.is_some() {
            formed::back_stays(
                a.part(frame, label),
                width,
                depth,
                seat - UPRIGHT_SEAT_HEIGHT,
                joints.feet,
            );
        } else if let Some(mount) = back_mount {
            let inset = back.rotation * Vec3::Y * 0.003;
            mount.build(
                a,
                o,
                frame,
                depth,
                (pan_bottom, seat),
                joints.feet.map(|p| p + inset),
            );
        } else {
            for side in [-1.0, 1.0] {
                a.part(frame, label).rod(
                    Vec3::new(side * width * 0.38, seat - 0.04, 0.17),
                    back.transform_point(Vec3::new(side * back_width * 0.38, 0.045, 0.015)),
                    0.012,
                );
            }
        }
    }

    fn spindles(
        &self,
        a: &mut Assembly,
        program: &ChairProgram,
        fitted: bool,
        has_pan_mount: bool,
    ) -> Joints {
        let Vec2 {
            x: back_width,
            y: back_height,
        } = self.size;
        let back = self.pose;
        // Bentwood crest and individual spindles, with open space between them.
        let count = (back_width / program.spindle_pitch).round().max(3.0) as usize;
        let radius = if fitted {
            (back_width / count as f32 * 0.13).clamp(0.006, 0.010)
        } else {
            0.014
        };
        for i in 0..=count {
            let x = (i as f32 / count as f32 - 0.5) * back_width;
            a.part(program.frame_surface, "chair").rod(
                back.transform_point(Vec3::new(x, 0.0, 0.0)),
                back.transform_point(Vec3::new(x * 0.9, back_height, 0.0)),
                radius,
            );
        }
        a.part(program.back_surface, "chair").cuboid(
            Vec3::new(back_width + 0.035, 0.07, 0.04),
            0.015,
            back.with_translation(back.transform_point(Vec3::Y * (back_height - 0.02))),
        );
        if fitted {
            // Both ends of each dowel seat in a rail, including on padded chairs.
            a.part(program.frame_surface, "chair").cuboid(
                Vec3::new(back_width + 2.6 * radius, 0.027, 0.033),
                0.006,
                back.with_translation(back.transform_point(Vec3::Y * 0.007)),
            );
        } else if program.formed_seat.is_some() {
            let foot = |x| back.transform_point(Vec3::X * x);
            a.part(program.frame_surface, "chair").rod(
                foot(-back_width * 0.5),
                foot(back_width * 0.5),
                0.014,
            );
        }
        // Align the stays with two spindle feet, including on archived
        // upholstered models that predate the lower rail.
        let half_span = if has_pan_mount {
            back_width * (0.5 - (count as f32 / 6.).round() / count as f32)
        } else {
            back_width / 3.
        };
        Joints {
            feet: [-1., 1.].map(|side| back.transform_point(Vec3::X * (side * half_span))),
            crown: [Vec3::ZERO; 2], // Dining spindles do not carry a headrest.
        }
    }

    fn solid(&self, a: &mut Assembly, program: &ChairProgram, fitted: bool) -> Joints {
        let Vec2 {
            x: back_width,
            y: back_height,
        } = self.size;
        let back = self.pose;
        let g = a.part(program.back_surface, "chair");
        let grid = shell(
            g,
            program,
            back_width,
            back_height,
            [
                program.curvature,
                program.taper,
                0.13,
                program.shell_thickness,
                program.lumbar,
                program.shoulder_flare,
            ],
            back,
        );
        let crown = [4, 8].map(|col| grid.point(g, 8, col, 0.5));
        let feet = if fitted {
            // A broad bent strap can show through a thin, deeply cupped back
            // even when its centreline ends inside the lower edge. Carry it
            // on the rear face using the local slope of the actual shell.
            let pads = [3, 9].map(|col| rear_pad(g, grid, col, back_width, back_height));
            let frame = a.part(program.frame_surface, "chair");
            pads.map(|(pose, size, socket)| {
                frame.cuboid(size, 0.0025, pose);
                socket
            })
        } else {
            [-1., 1.].map(|side| {
                back.transform_point(Vec3::new(
                    side * back_width / 3.,
                    0.003,
                    program.curvature * (5. / 9.) + program.shell_thickness * 0.5,
                ))
            })
        };
        Joints { feet, crown }
    }
}

// A shallow rear pad follows the first strip of the formed shell. Both the
// finish and the mounting socket share this pose at every cup and recline.
fn rear_pad(
    g: &Geometry,
    grid: ChairBackGrid,
    col: usize,
    width: f32,
    height: f32,
) -> (Transform, Vec3, Vec3) {
    let base = grid.point(g, 0, col, 1.);
    let above = grid.point(g, 1, col, 1.);
    let x = (grid.point(g, 0, col + 1, 1.) - grid.point(g, 0, col - 1, 1.)).normalize();
    let normal = x.cross(above - base).normalize();
    let up = normal.cross(x);
    let length = (height * 0.15)
        .clamp(0.024, 0.044)
        .min((above - base).length() * 1.5);
    let size = Vec3::new((width * 0.088).clamp(0.026, 0.044), length, 0.012);
    let center = base + up * (length * 0.50) + normal * (size.z * 0.5 - 0.001);
    let pose = Transform::from_translation(center)
        .with_rotation(Quat::from_mat3(&Mat3::from_cols(x, up, normal)));
    (pose, size, base + up * 0.003 + normal * (size.z - 0.002))
}
