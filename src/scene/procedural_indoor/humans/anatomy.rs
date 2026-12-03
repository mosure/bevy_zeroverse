//! Semantic regions on the pinned Anny fullbody_default quad topology.
//! Skinning weights describe deformation, not tissue: the oris influence also
//! covers philtrum/chin, and metacarpals belong to the uncovered palm.
//! This small vermilion mask follows existing mouth edge loops through every
//! phenotype and pose, without adding coincident coloured geometry.
/// Quad assembly visits the reference faces in order. Traverse the sparse mouth
/// loops once instead of searching them again for each of the two triangles.
pub(super) fn lip_flags() -> impl Iterator<Item = bool> {
    let mut lips = LIP_FACES.iter().copied().peekable();
    (0..).map(move |i| lips.next_if_eq(&i).is_some())
}
pub(super) fn lip_quads(faces: &[i64]) -> impl Iterator<Item = &[i64; 4]> {
    let quads = faces.as_chunks::<4>().0;
    LIP_FACES.iter().filter_map(move |&i| quads.get(i))
}
pub(super) fn lip_bounds(
    vertices: &[bevy::math::Vec3],
    faces: &[i64],
) -> (bevy::math::Vec3, bevy::math::Vec3) {
    use bevy::math::Vec3;
    lip_quads(faces)
        .flatten()
        .map(|&i| vertices[i as usize])
        .fold(
            (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
            |(lo, hi), p| (lo.min(p), hi.max(p)),
        )
}
const LIP_FACES: &[usize] = &[
    260, 262, 263, 264, 265, 267, 268, 269, 271, 273, 274, 275, 276, 278, 279, 280, 283, 284, 287,
    288, 289, 290, 291, 292, 293, 295, 296, 297, 298, 299, 305, 306, 307, 311, 312, 313, 314, 318,
    319, 320, 321, 322, 323, 324, 325, 326, 327, 328, 329, 330, 331, 332, 333, 334, 337, 338, 430,
    435, 438, 446, 449, 494, 3253, 3254, 3255, 3256, 3257, 3283, 3284, 3285, 3286, 3287, 3288,
    3327, 3328, 3329, 3330, 3331, 3357, 3358, 3359, 3360, 3361, 3362, 4871, 4881, 4883, 4885, 4886,
    4887, 4888, 4889, 4904, 4905, 4907, 4910, 4911, 6864, 6866, 6867, 6868, 6869, 6871, 6872, 6873,
    6875, 6876, 6877, 6878, 6879, 6882, 6883, 6884, 6887, 6888, 6891, 6892, 6893, 6894, 6895, 6896,
    6897, 6899, 6900, 6901, 6902, 6903, 6909, 6910, 6911, 6915, 6916, 6917, 6918, 6922, 6923, 6924,
    6925, 6926, 6927, 6928, 6929, 6930, 6931, 6932, 6933, 6934, 6935, 6936, 6937, 6938, 6940, 6941,
    6942, 6944, 6950, 7047, 7093, 9849, 9850, 9851, 9852, 9853, 9879, 9880, 9881, 9882, 9883, 9884,
    9923, 9924, 9925, 9926, 9927, 9953, 9954, 9955, 9956, 9957, 9958, 11573, 11582, 11584, 11586,
    11587, 11588, 11589, 11590, 11605, 11606, 11608, 11611, 11612, 11643, 13316, 13317,
];
