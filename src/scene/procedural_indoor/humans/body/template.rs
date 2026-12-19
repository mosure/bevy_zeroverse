//! The scene solver poses a fitted template itself. Asking Anny for an
//! identity pose would also skin every vertex, only to discard that result.
use burn_human::{data::reference::TensorData, model::kinematics, AnnyBody};

pub(super) struct Template {
    pub vertices: Vec<f64>,
    pub heads: Vec<f64>,
    /// Full joint frames are needed only by neural motion binding.
    pub frames: Option<Vec<f64>>,
}

/// Apply the selected shape in reference order. A coefficient covers one
/// contiguous slab of XYZ offsets. Walking it once skips zero-weight slabs
/// entirely and keeps the additions for every component in the original order.
fn shape(base: &TensorData<f64>, deltas: &TensorData<f64>, weights: &[f64]) -> TensorData<f64> {
    let n = base.data.len();
    assert_eq!(base.shape, [n / 3, 3]);
    assert_eq!(deltas.shape, [weights.len(), n / 3, 3]);
    assert_eq!(deltas.data.len(), weights.len() * n);
    let mut data = base.data.clone();
    for (&w, row) in weights.iter().zip(deltas.data.chunks_exact(n)) {
        if w != 0.0 {
            for (value, &offset) in data.iter_mut().zip(row) {
                *value += w * offset;
            }
        }
    }
    TensorData {
        data,
        shape: vec![1, n / 3, 3],
    }
}

pub(super) fn fit(body: &AnnyBody, phenotype: &[f64], frames: bool) -> Template {
    let refs = &body.metadata().static_data;
    let weights = body
        .phenotype_evaluator()
        .weights(&TensorData {
            shape: vec![1, phenotype.len()],
            data: phenotype.to_vec(),
        })
        .expect("valid AnnyBody phenotype");
    let vertices = shape(&refs.template_vertices, &refs.blendshapes, &weights.data);
    // Anny places each joint's origin at its fitted head. No rotation is
    // needed to read this translation on the procedural pose path.
    let heads = shape(
        &refs.template_bone_heads,
        &refs.bone_heads_blendshapes,
        &weights.data,
    );
    let frames = frames.then(|| {
        let tails = shape(
            &refs.template_bone_tails,
            &refs.bone_tails_blendshapes,
            &weights.data,
        );
        kinematics::rest_bone_poses_from_heads_tails(&heads, &tails, &refs.bone_rolls_rotmat)
            .expect("valid AnnyBody rest frames")
            .data
    });
    Template {
        vertices: vertices.data,
        heads: heads.data,
        frames,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_human::AnnyInput;

    #[test]
    fn fitted_templates_match_full_forward_for_every_vertex_and_bone() {
        use rand::{Rng, SeedableRng};
        let body = super::super::reference();
        let count = body.metadata().metadata.phenotype_labels.len();
        let mut rng = rand::rngs::StdRng::seed_from_u64(39851);
        for case in 0..16 {
            let features: Vec<f64> = (0..count)
                .map(|_| match case {
                    0 => 0.0,
                    1 => 0.5,
                    2 => 1.,
                    _ => rng.random_range(0.0..1.0),
                })
                .collect();
            let output = body
                .forward(AnnyInput {
                    phenotype_inputs: Some(&features),
                    ..Default::default()
                })
                .unwrap();
            for bind in [false, true] {
                let fitted = fit(body, &features, bind);
                let same = |a: &[f64], b: &[f64]| {
                    assert_eq!(a.len(), b.len());
                    for (i, (x, y)) in a.iter().zip(b).enumerate() {
                        assert_eq!(x.to_bits(), y.to_bits(), "case {case} component {i}");
                    }
                };
                same(&fitted.vertices, &output.rest_vertices.data);
                let frames = &output.rest_bone_poses.data;
                let (heads, rest) = fitted.heads.as_chunks::<3>();
                let (matrices, tail) = frames.as_chunks::<16>();
                assert!(rest.is_empty() && tail.is_empty());
                assert_eq!(heads.len(), matrices.len());
                for (v, m) in heads.iter().zip(matrices) {
                    same(v, &[m[3], m[7], m[11]]);
                }
                assert_eq!(fitted.frames.is_some(), bind);
                if let Some(poses) = fitted.frames {
                    same(&poses, frames);
                }
            }
        }
    }
}
