use super::*;

/// Four repeating holes (or yarn crossings) per tile. A box mip can still
/// alias their alternating rows even when only two texels describe a pitch.
/// Use the whole repeat's response at that scale. Trilinear filtering fades
/// the resolved finish through a half-contrast intermediate level.
pub(super) fn images(face: &Facing, period: Vec2) -> [Image; 3] {
    let maps = sheet::metric_maps::<32>(period, |uv| face.point(uv));
    let mut images = filter::images(maps, 32);
    let [colors, normals, orm] = images
        .each_mut()
        .map(|image| image.data.as_mut().unwrap().as_chunks_mut::<4>().0);
    let mean_color = *colors.last().unwrap();
    let mean_normal = *normals.last().unwrap();
    let mean_orm = *orm.last().unwrap();
    let decode = |p: [u8; 4]| {
        (Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32) / 127.5 - Vec3::ONE).normalize_or(Vec3::Z)
    };
    let n_far = decode(mean_normal);
    let moment = |r: u8| (r as f32 / 255.).powi(4);
    let r_far = moment(mean_orm[1]);
    let linear = srgb8_table();
    let mut transfer = mip_transfer::ColorTransfer::new();
    let fine_end = 32 * 32;
    let transition_end = fine_end + 16 * 16;
    for i in fine_end..transition_end {
        for (local, mean) in colors[i][..3].iter_mut().zip(mean_color) {
            *local = transfer.encode(0.5 * (linear[*local as usize] + linear[mean as usize]));
        }
        let n = (decode(normals[i]) + n_far) * 0.5;
        let length = n.length().clamp(0.0001, 1.);
        normals[i] = filter::encode(n / length);
        let variance = (1. - length) / length;
        let r4 = 0.5 * (moment(orm[i][1]) + r_far) + variance;
        orm[i][1] = (255. * r4.min(1.).sqrt().sqrt()).round() as u8;
    }
    colors[transition_end..].fill(mean_color);
    normals[transition_end..].fill(mean_normal);
    orm[transition_end..].fill(mean_orm);
    images
}
