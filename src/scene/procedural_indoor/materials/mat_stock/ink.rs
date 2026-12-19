//! Opaque printing follows the embossed tool or cork under it. Each
//! used colour shares the parent maps, scale and sampler in this room.
use super::*;

const FIRST: usize = 2600;
const FACES: [(Surface, usize); 5] = [
    (Surface::Rubber, 1002),
    (Surface::Rubber, 1003),
    (Surface::Rubber, 1004),
    (Surface::FabricAlt, 652),
    (Surface::FabricAlt, 653),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) enum Ink {
    Chalk,
    Slate,
    Pigment,
}

impl Ink {
    const ALL: [Self; 3] = [Self::Chalk, Self::Slate, Self::Pigment];

    pub(crate) fn slot(self, facing: Stock) -> usize {
        FIRST + (facing as usize) * Self::ALL.len() + self as usize
    }

    fn on(self, base: &StandardMaterial, seed: u64, code: usize) -> StandardMaterial {
        let mut r = stream(seed, u64::from_le_bytes(*b"GripTint") ^ code as u64);
        let color = match self {
            Self::Chalk => Color::hsl(
                r.random_range(22.0..66.),
                r.random_range(0.07..0.26),
                r.random_range(0.69..0.89),
            ),
            Self::Slate => Color::hsl(
                r.random_range(175.0..288.),
                r.random_range(0.08..0.31),
                r.random_range(0.09..0.21),
            ),
            Self::Pigment => Color::hsl(
                r.random_range(0.0..360.),
                r.random_range(0.33..0.68),
                r.random_range(0.43..0.66),
            ),
        };
        StandardMaterial {
            base_color: color,
            base_color_texture: None,
            ..base.clone()
        }
    }
}

pub(in super::super) fn parent(surface: Surface, slot: usize) -> Option<usize> {
    let &(s, base) = FACES.get(slot.checked_sub(FIRST)? / Ink::ALL.len())?;
    (s == surface).then_some(base)
}

pub(in super::super) fn install(
    scene: &IndoorManifest,
    materials: &mut impl AssetStore<StandardMaterial>,
    selection: Option<&MaterialSelection>,
    variants: &mut BTreeMap<(Surface, usize), Handle<StandardMaterial>>,
) {
    if scene.generator_version < mats::Print::VERSION {
        return;
    }
    let mut used = [false; FACES.len() * Ink::ALL.len()];
    if let Some(s) = selection {
        for (i, flag) in used.iter_mut().enumerate() {
            *flag = s
                .finishes
                .contains(&(FACES[i / Ink::ALL.len()].0, FIRST + i));
        }
    } else {
        for o in &scene.objects {
            if o.kind == ObjectKind::ExerciseMat {
                if let Some(p) = mats::Print::for_mat(o, scene.generator_version) {
                    let k = p.ink.slot(mats::PracticeMat::for_object(o).facing);
                    used[k - FIRST] = true;
                }
            }
        }
    }
    for (i, _) in used.iter().enumerate().filter(|(_, v)| **v) {
        let key = FACES[i / Ink::ALL.len()];
        let Some(base) = variants.get(&key).and_then(|id| materials.get(id)) else {
            debug_assert!(false, "unavailable exercise mat facing {key:?}");
            continue;
        };
        let slot = FIRST + i;
        let printed = Ink::ALL[i % Ink::ALL.len()].on(base, scene.material_seed(), slot);
        variants.insert((key.0, slot), materials.add(printed));
    }
}

#[cfg(test)]
mod tests;
