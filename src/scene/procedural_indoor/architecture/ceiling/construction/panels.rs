use super::*;
mod blades;
mod clouds;
mod legacy;
#[cfg(test)]
mod tests;

const CARRIER_X: f32 = 0.32;
const CARRIER_WIDTH_M: f32 = 0.028;
const HANGER_Z: f32 = 0.38;

pub(super) fn build(
    mesh: Option<&mut Assembly>,
    scene: &IndoorManifest,
    f: &Frame,
    camber: f32,
    taper: f32,
    phase: f32,
) -> Vec<Vec3> {
    let top = f.height * 0.77;
    let xs = [-f.length * CARRIER_X, f.length * CARRIER_X];
    let zs = [-f.width * HANGER_Z, f.width * HANGER_Z];
    let anchors = xs
        .into_iter()
        .flat_map(|x| zs.map(|z| Vec3::new(x, top + 0.014, z)))
        .collect();
    let Some(a) = mesh else { return anchors };
    let rail_width = match f.m.panel_cut(scene) {
        Some(PanelCut::Cloud {
            outline,
            corner_fraction,
        }) => clouds::draw(f.part(a, Surface::Fabric), f, top, outline, corner_fraction),
        Some(PanelCut::Blades {
            edge,
            pair_offset,
            end_setback,
            depth_fraction,
        }) => {
            let bank = blades::Bank::new(f, edge, pair_offset, end_setback, depth_fraction);
            let surface = if f.m.system == CeilingSystem::TimberSlats {
                Surface::Wood
            } else {
                Surface::Fabric
            };
            bank.draw(f.part(a, surface), top, camber, taper, phase);
            // Cover the outer blades even on tightly pitched or paired banks.
            f.width * 0.996
        }
        None => {
            legacy::draw(a, f, camber, taper, phase);
            f.width * 0.92
        }
    };
    for x in xs {
        f.block(
            a,
            Surface::Metal,
            Vec3::new(x, top + 0.007, 0.),
            Vec3::new(CARRIER_WIDTH_M, 0.016, rail_width),
            0.002,
        );
    }
    anchors
}
