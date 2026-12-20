//! Keep each padded room's object and skeleton indices local to that room.
use super::{Layout, read, values};
use crate::dataset::ZeroverseSample;
use anyhow::{Context, Result, bail, ensure};
use bevy_zeroverse::sample::{HumanPoseSample, ObjectObbSample};
use safetensors::{Dtype, SafeTensors};

fn names(tensors: &SafeTensors<'_>, name: &str) -> Result<Vec<String>> {
    let Ok(tensor) = tensors.tensor(name) else {
        return Ok(Vec::new());
    };
    ensure!(
        tensor.dtype() == Dtype::U8 && tensor.shape().len() == 1,
        "invalid {name}"
    );
    serde_json::from_slice(tensor.data()).with_context(|| format!("invalid {name}"))
}

pub(super) fn objects(
    tensors: &SafeTensors<'_>,
    samples: &mut [ZeroverseSample],
    layout: Layout,
) -> Result<()> {
    let Ok(center) = tensors.tensor("object_obb_center") else {
        ensure!(
            [
                "object_obb_scale",
                "object_obb_rotation",
                "object_obb_class_idx",
                "object_obb_instance_ids"
            ]
            .iter()
            .all(|name| tensors.tensor(name).is_err()),
            "incomplete object bounds"
        );
        return Ok(());
    };
    let &[count, 3] = layout.room_shape(center.shape(), "object_obb_center")? else {
        bail!("invalid object_obb_center shape");
    };
    let vectors = layout.shape(&[count, 3]);
    let ids = layout.shape(&[count]);
    let centers = read::<[f32; 3]>(tensors, "object_obb_center", Dtype::F32, &vectors)?;
    let scales = read::<[f32; 3]>(tensors, "object_obb_scale", Dtype::F32, &vectors)?;
    let rotations = read::<[f32; 4]>(
        tensors,
        "object_obb_rotation",
        Dtype::F32,
        &layout.shape(&[count, 4]),
    )?;
    let classes = read::<i64>(tensors, "object_obb_class_idx", Dtype::I64, &ids)?;
    let instances = tensors
        .tensor("object_obb_instance_ids")
        .is_ok()
        .then(|| read::<i64>(tensors, "object_obb_instance_ids", Dtype::I64, &ids))
        .transpose()?;
    let labels = names(tensors, "object_obb_class_names")?;
    for (room, sample) in samples.iter_mut().enumerate() {
        for i in room * count..(room + 1) * count {
            let class = classes[i];
            if class < 0 {
                continue;
            }
            let class_name = if labels.is_empty() {
                "unknown".into()
            } else {
                labels
                    .get(usize::try_from(class)?)
                    .context("invalid object class index")?
                    .clone()
            };
            sample.object_obbs.push(ObjectObbSample {
                instance_id: instances.as_ref().map(|ids| ids[i]).filter(|id| *id >= 0),
                center: centers[i],
                scale: scales[i],
                rotation: rotations[i],
                class_name,
            });
        }
    }
    Ok(())
}

pub(super) fn poses(
    tensors: &SafeTensors<'_>,
    samples: &mut [ZeroverseSample],
    layout: Layout,
    steps: usize,
) -> Result<()> {
    let Ok(position) = tensors.tensor("human_pose_position") else {
        ensure!(
            tensors.tensor("human_pose_rotation").is_err(),
            "incomplete human pose"
        );
        return Ok(());
    };
    let (times, humans, bones) =
        match *layout.room_shape(position.shape(), "human_pose_position")? {
            [t, h, b, 3] if t == steps => (t, h, b),
            // Older archives store just one pose per room.
            [h, b, 3] => (1, h, b),
            _ => bail!("invalid human_pose_position shape"),
        };
    ensure!(
        position.dtype() == Dtype::F32 && humans > 0 && bones > 0,
        "invalid human_pose_position"
    );
    let positions = values::<[f32; 3]>(position.data())?;
    let mut shape = position.shape().to_vec();
    *shape.last_mut().context("empty pose shape")? = 4;
    let rotations = read::<[f32; 4]>(tensors, "human_pose_rotation", Dtype::F32, &shape)?;
    let counts = tensors
        .tensor("human_count")
        .is_ok()
        .then(|| read::<i64>(tensors, "human_count", Dtype::I64, &layout.shape(&[])))
        .transpose()?;
    let ids = tensors
        .tensor("human_instance_ids")
        .is_ok()
        .then(|| {
            read::<i64>(
                tensors,
                "human_instance_ids",
                Dtype::I64,
                &layout.shape(&[humans]),
            )
        })
        .transpose()?;
    let bone_names = names(tensors, "human_pose_bone_names")?;
    let parents = if let Ok(t) = tensors.tensor("human_pose_bone_parents") {
        ensure!(
            t.dtype() == Dtype::I64 && t.shape().len() == 1,
            "invalid bone parents"
        );
        values::<i64>(t.data())?.into_owned()
    } else {
        Vec::new()
    };
    ensure!(
        bone_names.len() <= bones && parents.len() <= bones,
        "skeleton metadata exceeds pose tensor"
    );
    for (room, sample) in samples.iter_mut().enumerate() {
        let count = if let Some(counts) = &counts {
            usize::try_from(counts[room]).context("invalid human count")?
        } else if let Layout::Batch(_) = layout {
            sample
                .indoor
                .as_ref()
                .map_or(humans, |scene| scene.humans.len())
        } else {
            humans
        };
        ensure!(count <= humans, "human_count exceeds pose tensor");
        sample.human_bone_names.clone_from(&bone_names);
        sample.human_bone_parents.clone_from(&parents);
        if let Some(ids) = &ids {
            sample.human_instance_ids = ids[room * humans..room * humans + count].to_vec();
        } else if let Layout::Batch(_) = layout {
            sample.human_instance_ids = (0..count as i64).collect();
        }
        for step in 0..times {
            let mut poses = Vec::with_capacity(count);
            for human in 0..count {
                let start = ((room * times + step) * humans + human) * bones;
                poses.push(HumanPoseSample {
                    bone_positions: positions[start..start + bones].to_vec(),
                    bone_rotations: rotations[start..start + bones].to_vec(),
                });
            }
            sample.human_pose_steps.push(poses);
        }
        sample.human_poses = sample.human_pose_steps.first().cloned().unwrap_or_default();
    }
    Ok(())
}
