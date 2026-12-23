//! One waste arm and water seal per cabinet, including asymmetric double bowls.
//! These stay fixed when the door moves. They share the strainer's draw and label.
use super::*;

pub(super) const VERSION: u32 = 558;
const SIDES: u32 = 10;

fn outlet(bowl: &program::Basin) -> Vec3 {
    let fitting = bowl.waste.as_ref().expect("fitted sink waste");
    Vec3::new(
        bowl.drain.x,
        bowl.floor_m - fitting.outlet_depth(bowl.drain_radius),
        bowl.drain.y,
    )
}

pub(super) fn build(a: &mut Assembly, plan: &program::SinkProgram, back_z: f32) {
    // Use the outlet with the most space for the return bend. Put a shared tee
    // below both strainers so even a high secondary basin clears the lower bowl.
    let mut bowls = plan.basins.iter();
    let mut primary = bowls.next().expect("sink basin");
    let mut secondary = bowls.next();
    if let Some(other) = secondary.as_mut() {
        if other.drain.y > primary.drain.y {
            std::mem::swap(&mut primary, other);
        }
    }
    let inlet = outlet(primary);
    let space = inlet.z - back_z;
    let bend = (space * 0.216).min(0.052);
    let pipe = (bend * 0.43).min(0.019);
    let tee_y = secondary.map_or(inlet.y, |b| inlet.y.min(outlet(b).y)) - 0.096;
    let low = tee_y - 2.45 * bend;
    let metal = a.part(Surface::Chrome, "sink");

    // Embed the ends inside the fittings. Do not leave competing
    // coplanar caps or run the pipe through the outside of the back panel.
    let mut path = [inlet - Vec3::Y * 0.010; 13];
    for (i, p) in path[1..8].iter_mut().enumerate() {
        let (s, c) = (TAU / 12. * i as f32).sin_cos();
        *p = Vec3::new(inlet.x, low - bend * s, inlet.z - bend * (1. - c));
    }
    for (i, p) in path[8..12].iter_mut().enumerate() {
        let (s, c) = (TAU / 12. * i as f32).sin_cos();
        *p = Vec3::new(inlet.x, low + bend * (0.78 + s), inlet.z - bend * (3. - c));
    }
    path[12] = Vec3::new(inlet.x, path[11].y, back_z - 0.001);
    metal.planar_tube(&path, pipe, SIDES, Vec3::X);
    coupling(metal, primary, pipe);
    metal.lathe(
        &[
            (pipe * 0.94, 0.),
            (pipe * 1.86, 0.),
            (pipe * 1.86, 0.006),
            (pipe * 0.94, 0.014),
        ],
        SIDES,
        Transform::from_translation(path[12]).with_rotation(Quat::from_rotation_x(TAU / 4.)),
    );

    if let Some(other) = secondary {
        let end = outlet(other);
        let span = inlet.xz().distance(end.xz());
        let dir = (inlet - end).with_y(0.).normalize();
        let turn = bend.min(span * 0.24);
        let mut branch = [end - Vec3::Y * 0.010; 6];
        for (i, p) in branch[1..5].iter_mut().enumerate() {
            let (s, c) = (TAU / 12. * i as f32).sin_cos();
            *p = (end + dir * (turn * (1. - c)))
                .with_y(tee_y + (span - turn) * 0.02 + turn * (1. - s));
        }
        branch[5] = inlet.with_y(tee_y);
        metal.planar_tube(&branch, pipe * 0.88, SIDES, dir.cross(Vec3::Y));
        coupling(metal, other, pipe * 0.88);
    }
}

fn coupling(g: &mut Geometry, bowl: &program::Basin, pipe: f32) {
    let top = outlet(bowl);
    let collar = (bowl.drain_radius * 0.68).max(pipe * 1.22);
    g.lathe(
        &[
            (pipe * 0.94, -0.029),
            (pipe * 1.22, -0.025),
            (pipe * 1.22, -0.014),
            (collar, -0.004),
            // The base of a waste fitting is only 9% of its seat radius.
            // A fixed penetration can poke into the throat on a narrow bowl.
            (
                (bowl.drain_radius * 0.60).min(pipe * 0.94),
                (bowl.drain_radius * 0.05).min(0.0006),
            ),
        ],
        SIDES,
        Transform::from_translation(top),
    );
}
