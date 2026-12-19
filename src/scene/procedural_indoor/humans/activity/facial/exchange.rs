//! Local exchanges in a fast take. Use the admitted participants at the
//! recorded table, independently of the cameras and order of scene assembly.
use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Pair {
    lead: usize,
    reply: usize,
    seed: u64,
    dialogue: bool,
}

fn pairs(scene: &IndoorManifest) -> Vec<Pair> {
    if scene.generator_version < PHRASE_VERSION
        || scene.fast_human_motion.is_none()
        || scene.supported_activities.len() < 2
    {
        return Vec::new();
    }
    let mut choices = Vec::new();
    for a in &scene.supported_activities {
        let Some(face) = a.facial_motion.filter(|f| f.articulated) else {
            continue;
        };
        let Some(h) = scene.humans.iter().find(|h| h.id == a.actor_id) else {
            continue;
        };
        let Some(peer) = population::focused_tablemate(scene, h) else {
            continue;
        };
        let Some(other) = scene
            .supported_activities
            .iter()
            .find(|p| p.actor_id == peer)
            .and_then(|p| p.facial_motion)
            .filter(|f| f.articulated)
        else {
            continue;
        };
        if !face.speaking && !other.speaking {
            continue;
        }
        let (lead, reply) = if !face.speaking || (other.speaking && other.seed < face.seed) {
            (peer, h.id)
        } else {
            (h.id, peer)
        };
        // Give each sight line its own draw, including when both people
        // look at each other. A busy table can contain several conversations.
        let key = stream(
            face.seed ^ other.seed.rotate_left(27),
            u64::from_le_bytes(*b"FacePair"),
        )
        .random::<u64>();
        choices.push((key, lead, reply, face.speaking && other.speaking));
    }
    choices.sort_unstable();
    let mut pairs = Vec::new();
    for (seed, lead, reply, dialogue) in choices {
        if !pairs.iter().any(|p: &Pair| {
            [p.lead, p.reply]
                .iter()
                .any(|id| *id == lead || *id == reply)
        }) {
            pairs.push(Pair {
                lead,
                reply,
                seed,
                dialogue,
            });
        }
    }
    pairs
}

pub(in super::super) fn coordinate(
    scene: &IndoorManifest,
    participants: &mut BTreeMap<usize, runtime::Participant>,
) {
    for pair in pairs(scene) {
        let mut tracks = participants.iter_mut().filter_map(|(&id, p)| {
            if id != pair.lead && id != pair.reply {
                return None;
            }
            Some((id, &mut p.face_timeline.as_deref_mut()?.track))
        });
        if let (Some((first, a)), Some((_, b))) = (tracks.next(), tracks.next()) {
            if first == pair.lead {
                pair.time(a, b);
            } else {
                pair.time(b, a);
            }
        }
    }
}

impl Pair {
    fn time(self, a: &mut Track, b: &mut Track) {
        let mut rng = stream(self.seed, u64::from_le_bytes(*b"TurnTake"));
        if self.dialogue {
            trade_remarks([a, b], &mut rng);
        } else {
            react(a, b, &mut rng);
        }
    }
}

/// Merge the two original onset sequences on the common source clock. Defer
/// competing remarks to a handoff, sometimes interrupting near the end. A
/// person may keep the floor. Only onsets move, never a beat or a blink.
fn trade_remarks(tracks: [&mut Track; 2], rng: &mut impl Rng) {
    let mut next = [0; 2];
    let mut free = [f32::NEG_INFINITY; 2];
    let mut yield_at = [f32::NEG_INFINITY; 2];
    loop {
        let starts = [0, 1].map(|i| {
            tracks[i]
                .accents
                .get(next[i])
                .map_or(f32::INFINITY, |p| p.start - tracks[i].lead)
        });
        let i = usize::from(starts[1] < starts[0]);
        if !starts[i].is_finite() {
            break;
        }
        let start = starts[i].max(free[i]).max(yield_at[1 - i]);
        let accent = &mut tracks[i].accents[next[i]];
        if start > starts[i] {
            accent.start = start + tracks[i].lead;
        }
        let end = start + accent.duration;
        free[i] = end + rng.random_range(0.16..0.46);
        yield_at[i] = end
            + if rng.random_bool(0.23) {
                -rng.random_range(0.24..0.58) * accent.duration
            } else {
                rng.random_range(-0.16..0.35)
            };
        next[i] += 1;
    }
}

/// A listener can respond with a brow or smile just after a stressed beat.
/// Keep independent reactions and quiet intervals. Never add a speaking role.
fn react(speaker: &Track, listener: &mut Track, rng: &mut impl Rng) {
    let mut free = f32::NEG_INFINITY;
    let mut cues = speaker
        .accents
        .iter()
        .filter_map(|a| {
            let Delivery::Phrase(p) = a.delivery else {
                return None;
            };
            Some(a.start - speaker.lead + a.duration * p.stress)
        })
        .peekable();
    for expression in &mut listener.accents {
        let start = (expression.start - listener.lead).max(free);
        while cues.next_if(|&t| t < start - 0.2).is_some() {}
        let mut onset = start;
        if let Some(cue) = cues.next_if(|&t| t <= start + 0.72) {
            if rng.random_bool(0.78) {
                onset = start.max(cue + rng.random_range(0.17..0.55));
            }
        }
        expression.start = onset + listener.lead;
        free = onset + expression.duration + 0.40;
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
pub(in super::super) fn dialogue(scene: &IndoorManifest) -> Option<[usize; 2]> {
    pairs(scene)
        .into_iter()
        .find(|p| p.dialogue)
        .map(|p| [p.lead, p.reply])
}

#[cfg(test)]
pub(in super::super) const POLICY: &str = r#"{"engine":"procedural","fraction":1,"frames":320,"max_actors":12,"locomotion_fraction":0,"prompt_sampling":{"gesture":1}}"#;

#[cfg(test)]
mod tests;
