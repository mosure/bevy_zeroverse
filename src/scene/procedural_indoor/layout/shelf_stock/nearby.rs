//! Let a ledge serve a neighbouring activity. Use the nearest example of
//! each activity, so a bank of desks doesn't multiply the stocking odds.
use super::*;

#[derive(Default)]
pub(super) struct Activity {
    pub office: f32,
    pub sound: f32,
    pub service: f32,
    pub speaker: bool,
    pub files: bool,
}

pub(super) fn activity(room: &IndoorManifest, support: &IndoorObject) -> Activity {
    use ObjectKind::*;
    let zone = |o: &IndoorObject| {
        room.program
            .as_ref()
            .and_then(|p| p.containing_zone(o.position.xz()))
    };
    let here = zone(support);
    let mut office = 0_f32;
    let mut sound = 0_f32;
    let mut service = 0_f32;
    let mut speaker = false;
    let mut files = false;
    for o in &room.objects {
        if o.neighbor {
            continue;
        }
        if o.support == Some(support.id) {
            speaker |= o.kind == Speaker;
            files |= matches!(o.kind, DeskOrganizer | DocumentTray | Notebook);
        }
        let channel = match o.kind {
            Printer | Desk | ReceptionDesk | TeachingBoard | Whiteboard => &mut office,
            Monitor | Display | Laptop | Projector | ProjectionScreen | PcTower => &mut sound,
            KitchenCounter | EspressoMachine | CoffeeMaker | ServiceCounter | KitchenSink
            | DrinkDispenser | Dishwasher | Kettle => &mut service,
            _ => continue,
        };
        let d2 = o.position.xz().distance_squared(support.position.xz());
        let near = 1. - d2 / (2.75 * 2.75);
        if near > *channel && zone(o) == here {
            *channel = near;
        }
    }

    Activity {
        office,
        sound,
        service,
        speaker,
        files,
    }
}

pub(super) fn supply(
    room: &IndoorManifest,
    support: &IndoorObject,
    height: f32,
    depth: f32,
    slots: usize,
) -> Option<(usize, ObjectKind)> {
    use ObjectKind::*;
    let mut rng = stream(support.seed, u64::from_le_bytes(*b"LedgeJob"));
    if rng.random_bool(0.49) {
        return None;
    }
    let Activity {
        office,
        sound,
        service,
        speaker,
        files,
    } = activity(room, support);
    // Trays need room to pull paper out. Reach matters less for reserve
    // dishes and less still for a small speaker facing into the room.
    let reachable = ((1.84 - height) / 0.53).clamp(0., 1.);
    let choices = [
        (
            Dishware,
            service * 1.6 * ((2.06 - height) / 0.52).clamp(0., 1.),
            depth > 0.164,
        ),
        (Speaker, sound * 0.53, !speaker),
        (DocumentTray, office * reachable, !files && depth > 0.30),
        (DeskOrganizer, office * reachable * 0.46, !files),
        (Notebook, office * reachable * 0.63, !files),
    ];
    let mut draw =
        rng.random::<f32>() * (0.58 + choices.iter().filter(|c| c.2).map(|c| c.1).sum::<f32>());
    for (kind, weight, eligible) in choices {
        if eligible {
            draw -= weight;
            if draw < 0. {
                return Some((rng.random_range(0..slots), kind));
            }
        }
    }
    None
}
