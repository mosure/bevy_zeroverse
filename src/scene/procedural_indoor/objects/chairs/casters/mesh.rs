use super::*;

/// Local X is the axle. Y=0 is the installed floor and the kingpin is at XZ=0.
pub(in super::super) struct CasterMesh {
    tread: Geometry,
    carrier: Geometry,
    finish: Surface,
    socket: Geometry,
    spoke_finish: Surface,
}

impl CasterMesh {
    pub(super) fn install(&self, a: &mut Assembly, yaw: f32, origin: Vec3) {
        let turn = yaw.sin_cos();
        a.part(self.spoke_finish, "chair")
            .append_translated(&self.socket, origin, Vec2::ZERO);
        a.part(Surface::Rubber, "chair")
            .append_yaw(&self.tread, turn, origin);
        a.part(self.finish, "chair")
            .append_yaw(&self.carrier, turn, origin);
    }
}

impl CasterSet {
    pub(in super::super) fn mesh(&self, stock: CasterStock, spoke_finish: Surface) -> CasterMesh {
        let mut mesh = CasterMesh {
            tread: Geometry::default(),
            carrier: Geometry::default(),
            finish: Surface::Plastic,
            socket: Geometry::default(),
            spoke_finish,
        };
        let r = self.radius;
        let axle = Vec3::new(0., r, -self.trail);
        let mount = Vec3::Y * self.mount_height();
        // The spoke ends at the kingpin centreline. Its stationary socket
        // surrounds the whole pin, including the half beyond the spoke tip.
        let bore = 0.43 * r;
        mesh.socket.lathe(
            &[(0., -0.006), (bore, -0.006), (bore, 0.006), (0., 0.006)],
            8,
            Transform::from_translation(mount),
        );
        let wheel =
            Transform::from_translation(axle).with_rotation(Quat::from_rotation_z(FRAC_PI_2));
        let pin_half_width = match stock {
            CasterStock::OpenTwin { .. } | CasterStock::HoodedTwin { .. } => {
                let shoulder = match stock {
                    CasterStock::OpenTwin { shoulder_fraction } => shoulder_fraction,
                    _ => 0.86,
                };
                let h = self.tyre_width * 0.5;
                let profile = [(0., -h), (r, -h), (r, 0.58 * h), (r * shoulder, h), (0., h)];
                // The dressed shoulder faces out. The flat inner face runs
                // beside the yoke. Turn the same blank over for the other side.
                let offset = 0.5 * self.track * Vec3::X;
                let mut tyre = Geometry::default();
                tyre.lathe(&profile, 12, wheel.with_translation(Vec3::ZERO));
                mesh.tread
                    .append_translated(&tyre, axle - offset, Vec2::ZERO);
                mesh.tread.append_yaw(&tyre, (0., -1.), axle + offset);
                mesh.carrier.tube(&[mount, axle], 0.27 * r, 8);
                let half = 0.5 * (self.track + self.tyre_width);
                if let CasterStock::HoodedTwin { half_angle_rad } = stock {
                    hood(&mut mesh.carrier, axle, r, half + 0.0025, half_angle_rad);
                }
                half + 0.001
            }
            CasterStock::ForkRoller {
                hub_fraction,
                width_fraction,
                fork_finish,
            } => {
                mesh.finish = fork_finish;
                let h = self.tyre_width * width_fraction;
                let hub = r * hub_fraction;
                // The recessed hub and tread meet on one shared ring per face.
                mesh.tread.lathe(
                    &[
                        (hub, -0.82 * h),
                        (0.88 * r, -h),
                        (r, -0.63 * h),
                        (r, 0.63 * h),
                        (0.88 * r, h),
                        (hub, 0.82 * h),
                    ],
                    16,
                    wheel,
                );
                mesh.carrier
                    .lathe(&[(0., -0.82 * h), (hub, -0.82 * h)], 16, wheel);
                mesh.carrier
                    .lathe(&[(hub, 0.82 * h), (0., 0.82 * h)], 16, wheel);

                // A pressed fork straddles the single wheel. Its bridge clears the
                // tyre, and the journal extends past both cheeks to retain the axle.
                let gauge = 0.12 * r;
                let cheek = h + 0.0017 + gauge * 0.5;
                let crown = Vec3::Y * (2. * r + 0.005);
                let arm = crown - axle;
                for sign in [-1., 1.] {
                    mesh.carrier.cuboid(
                        Vec3::new(gauge, arm.length(), 0.34 * r),
                        0.,
                        Transform::from_translation(
                            (crown + axle) * 0.5 + Vec3::X * (sign * cheek),
                        )
                        .with_rotation(Quat::from_rotation_x(arm.z.atan2(arm.y))),
                    );
                }
                mesh.carrier.cuboid(
                    Vec3::new(2. * cheek + gauge + 0.0014, 0.0036, 0.43 * r),
                    0.,
                    Transform::from_translation(crown),
                );
                mesh.carrier.tube(&[crown, mount], 0.23 * r, 8);
                cheek + gauge * 0.5 + 0.0007
            }
        };
        let pin = Vec3::X * pin_half_width;
        mesh.carrier.tube(&[axle - pin, axle + pin], 0.21 * r, 10);
        mesh
    }
}

/// An open-bottom moulded guard. Both cylindrical skins share smooth radial
/// normals along the arc. The turned edges and ends have the thickness of the plastic.
fn hood(g: &mut Geometry, axle: Vec3, r: f32, half_width: f32, half_angle: f32) {
    let inner = r + 0.0016;
    let outer = inner + 0.0022;
    let lip = 0.74 * r;
    let x = half_width;
    let inside_x = x - 0.0015;
    // A U-section leaves clearance on both faces of both tyres, with turned
    // down edges. The end faces close this section without capping the opening.
    let section = [
        (-x, outer),
        (x, outer),
        (x, lip),
        (inside_x, lip),
        (inside_x, inner),
        (-inside_x, inner),
        (-inside_x, lip),
        (-x, lip),
    ];
    let radial = |angle: f32| Vec3::new(0., angle.cos(), angle.sin());
    let point = |n: Vec3, (x, radius): (f32, f32)| axle + Vec3::X * x + n * radius;
    const STEPS: usize = 6;
    let arc = 2. * half_angle / STEPS as f32;
    let rays: [Vec3; STEPS + 1] = std::array::from_fn(|i| radial(-half_angle + i as f32 * arc));
    let mut v = 0.;
    for k in 0..section.len() {
        let from = section[k];
        let to = section[(k + 1) % section.len()];
        let tangent = Vec2::new(to.0 - from.0, to.1 - from.1);
        let length = tangent.length();
        let direction = tangent / length;
        let first = g.positions.len() as u32;
        for (i, &n) in rays.iter().enumerate() {
            let u = i as f32 * arc;
            let normal = (n * direction.x - Vec3::X * direction.y).to_array();
            g.positions
                .extend([point(n, from).to_array(), point(n, to).to_array()]);
            g.normals.extend([normal; 2]);
            g.uvs.extend([[u * from.1, v], [u * to.1, v + length]]);
        }
        for i in 0..STEPS as u32 {
            let a = first + 2 * i;
            g.indices.extend([a, a + 2, a + 3, a, a + 3, a + 1]);
        }
        v += length;
    }
    for (n, sign) in [(rays[0], -1.), (rays[STEPS], 1.)] {
        let outside = sign * Vec3::X.cross(n);
        for face in [[0, 1, 4, 5], [1, 2, 3, 4], [5, 6, 7, 0]] {
            g.metric_quad(face.map(|i| point(n, section[i])), outside);
        }
    }
}

#[cfg(test)]
#[path = "mesh_tests.rs"]
mod tests;
