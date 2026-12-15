use super::*;
use crate::scene::procedural_indoor::layout::IndoorObject;

pub(super) const FOLLOWUP_VERSION: u32 = 410;

/// A content change on the normalized room timeline. All cameras see the same page.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScreenPage {
    pub at: f32,
    pub content_seed: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScreenChange {
    pub object_id: usize,
    /// Normalized instant when the first alternate page becomes visible.
    pub at: f32,
    pub initial_content_seed: u64,
    pub next_page_seed: u64,
    /// A later page on the same powered panel.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub followup: Option<ScreenPage>,
}

pub(crate) fn display(kind: ObjectKind) -> Option<(Surface, screens::DisplayKind)> {
    use screens::DisplayKind;
    Some(match kind {
        ObjectKind::Laptop | ObjectKind::Monitor => (Surface::Screen, DisplayKind::Desktop),
        ObjectKind::Phone => (Surface::PhoneScreen, DisplayKind::Phone),
        ObjectKind::Display => (Surface::Television, DisplayKind::Television),
        _ => return None,
    })
}

impl ScreenChange {
    /// Index zero is the initial page. Each change takes effect at its reported instant.
    pub fn page_index_at(&self, progress: f32) -> usize {
        usize::from(progress >= self.at)
            + usize::from(self.followup.is_some_and(|p| progress >= p.at))
    }

    pub(super) fn sample(
        scene: &IndoorManifest,
        obj: &IndoorObject,
        assembly: &Assembly,
        policy: &IndoorMotionConfig,
    ) -> Option<Self> {
        let (surface, device) = display(obj.kind)?;
        let (first, followup) = pages(obj, policy, scene.generator_version)?;
        let ((_, label), _) = assembly
            .parts
            .iter()
            .find(|((s, _), g)| *s == surface && !g.indices.is_empty())?;
        let stock = scene.material_seed();
        let slot = materials::finish_slot(surface, label)
            .filter(|&s| scene.program.is_some() && materials::registered_finish(surface, s));
        let initial_content_seed =
            slot.map_or(stock, |s| variants::content_seed(stock, surface, s));
        (!screens::parameters_for(initial_content_seed, device).dormant).then_some(Self {
            object_id: obj.id,
            at: first.at,
            initial_content_seed,
            next_page_seed: first.content_seed,
            followup,
        })
    }
}

fn pages(
    obj: &IndoorObject,
    policy: &IndoorMotionConfig,
    version: u32,
) -> Option<(ScreenPage, Option<ScreenPage>)> {
    let mut main = stream(obj.seed, u64::from_le_bytes(*b"PageTurn"));
    let selected = main.random::<f32>() < policy.screen_change_fraction;
    let extra = if version >= FOLLOWUP_VERSION
        && policy.screen_followup_fraction > 0.
        && matches!(obj.kind, ObjectKind::Display | ObjectKind::Laptop)
    {
        let mut rng = stream(obj.seed, u64::from_le_bytes(*b"NextTurn"));
        (rng.random::<f32>() < policy.screen_followup_fraction
            && rng.random::<f32>() < policy.screen_change_fraction)
            .then_some(rng)
    } else {
        None
    };
    if !selected && extra.is_none() {
        return None;
    }
    let primary = ScreenPage {
        at: main.random_range(0.16..0.85),
        content_seed: main.random(),
    };
    let Some(mut extra) = extra else {
        return Some((primary, None));
    };
    // Leave at least a quarter of the clip to read each intervening page.
    // The two opportunities keep their own content and timing as selection changes.
    let range = if primary.at < 0.5 {
        primary.at + 0.25..0.94
    } else {
        0.06..primary.at - 0.25
    };
    let other = ScreenPage {
        at: extra.random_range(range),
        content_seed: extra.random(),
    };
    if !selected {
        Some((other, None))
    } else if other.at < primary.at {
        Some((other, Some(primary)))
    } else {
        Some((primary, Some(other)))
    }
}

#[cfg(test)]
mod tests;
