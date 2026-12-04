//! Population, model-driven human behavior, and mechanical motion stay separate.
use super::*;

pub(super) fn append(state: &EditorState, page: Page, v: &mut Vec<Item>) {
    if page != Page::People || state.draft["scene_type"] != "ProceduralIndoor" {
        return;
    }
    human(state, v);
    furnishings(state, v);
}

fn human(state: &EditorState, v: &mut Vec<Item>) {
    v.extend([
        section(
            "people.human-motion",
            "Human motion",
            "Animate people with fast procedural poses or the ARDY motion model.",
        ),
        toggle(
            "@motion",
            "Generate human motion",
            "Applies to the next generated room.",
        ),
    ]);
    if !state.draft["human_motion"].is_object() {
        return;
    }
    let engines: &[(&str, &str)] = if cfg!(feature = "human_motion") {
        &[("Fast procedural", "procedural"), ("ARDY model", "ardy")]
    } else {
        &[("Fast procedural", "procedural")]
    };
    v.push(choices(
        "/human_motion/engine",
        "Motion source",
        engines,
        "Procedural poses use the CPU. ARDY generates text-conditioned clips.",
    ));
    let fast = state.draft["human_motion"]["engine"] == "procedural";
    for (name, key, max, step) in [
        ("People selected for motion", "fraction", 1., 0.01),
        ("Walking share of movers", "locomotion_fraction", 1., 0.01),
        ("Walks with action stops", "sequence_fraction", 1., 0.01),
        ("Energetic movement", "energetic_fraction", 1., 0.01),
        ("Maximum moving people", "max_actors", 16., 1.),
    ] {
        v.push(num(
            &format!("/human_motion/{key}"),
            name,
            if key == "max_actors" { 1. } else { 0. },
            max,
            step,
            "Applies on regeneration. People move when their generated clip clears the room.",
        ));
    }
    for (index, name) in [
        (0, "Minimum walking distance (m)"),
        (1, "Maximum walking distance (m)"),
    ] {
        v.push(num(
            &format!("/human_motion/travel_distance_m/{index}"),
            name,
            crate::human_motion::MIN_WALK_METRES,
            crate::human_motion::MAX_WALK_METRES,
            0.1,
            "Total distance including turns. The default maximum is 15 m. Longer takes can include time resting at the endpoints.",
        ));
    }
    if fast {
        v.push(toggle(
            "/human_motion/fit_room_duration",
            "Fit take to room duration",
            "Use the metric room duration for walking pace, gestures and exercise cadence. Capturing more exposures samples the same motion more often.",
        ));
        v.push(num(
            "/human_motion/frames",
            "Clip frames (20 Hz)",
            40.,
            crate::human_motion::MAX_CLIP_FRAMES as f32,
            4.,
            "Set an authored take length. Editing the frame count turns off automatic fitting.",
        ));
        v.push(toggle(
            "/human_motion/strict",
            "Require every selected person to move",
            "Reject the room if clearance prevents all motion for a selected person.",
        ));
        v.push(Item::Action(
            "Play motion at real time",
            super::super::Action::ModelSpeed,
        ));
        v.push(section(
            "people.procedural-actions",
            "Standing actions",
            "Relative sampling weights for people away from seats and exercise stations.",
        ));
        for (label, key) in [
            ("Looking around", "idle"),
            ("Hand gestures and reaching", "gesture"),
            ("Stretching", "exercise"),
            ("Rhythmic movement", "dance"),
            ("Bending and floor pickups", "floor"),
        ] {
            v.push(num(
                &format!("/human_motion/prompt_sampling/{key}"),
                label,
                0.,
                10.,
                0.1,
                "Applies to the next generated room.",
            ));
        }
        return;
    }
    v.push(toggle(
        "/human_motion/dense_trajectory",
        "Condition every frame on the route",
        "Give the motion model an interpolated position and facing. Turn off to condition only at the waypoint frames.",
    ));
    v.push(section(
        "people.model",
        "Motion model & quality",
        "Inference quality, clip duration and batching. Edits never initialize models.",
    ));
    for (name, key, min, max, step) in [
        (
            "Clip frames (20 Hz)",
            "frames",
            40.,
            crate::human_motion::MAX_CLIP_FRAMES as f32,
            4.,
        ),
        ("Diffusion steps", "diffusion_steps", 1., 10., 1.),
        ("History frames", "history_frames", 0., 160., 4.),
        ("Inference batch size", "batch_size", 1., 8., 1.),
        ("Attempts per person", "max_attempts", 1., 3., 1.),
        ("Text guidance", "text_guidance", 0., 10., 0.1),
        ("Trajectory guidance", "trajectory_guidance", 0., 10., 0.1),
    ] {
        v.push(num(
            &format!("/human_motion/{key}"),
            name,
            min,
            max,
            step,
            "Applies on generation; collision rejection can retain a person as static.",
        ));
    }
    v.push(toggle(
        "/human_motion/strict",
        "Fail capture on rejected motion",
        "Otherwise the requested actor stays static.",
    ));
    v.push(Item::Action(
        "Play motion at model speed",
        super::super::Action::ModelSpeed,
    ));
    v.push(section(
        "people.prompts",
        "Behavior & prompt sampling",
        "Relative weights; at least one family must be nonzero.",
    ));
    for (name, key) in [
        ("Travel / chair transitions", "locomotion"),
        ("Hand gestures", "gesture"),
        ("Exercise", "exercise"),
        ("Dance", "dance"),
        ("Floor actions", "floor"),
        ("Idle / looking", "idle"),
    ] {
        v.push(num(
            &format!("/human_motion/prompt_sampling/{key}"),
            name,
            0.,
            10.,
            0.1,
            "Continuous procedural prompt sampling weight.",
        ));
    }
    v.extend([
        num(
            "/human_motion/prompt_sampling/style_fraction",
            "Posture & gaze variation",
            0.,
            1.,
            0.01,
            "Fraction of prompts with an additional style cue.",
        ),
        num(
            "/human_motion/prompt_sampling/max_sequence_actions",
            "Maximum action stops",
            1.,
            2.,
            1.,
            "Stops during compound walking sequences.",
        ),
        section(
            "people.custom-motion",
            "Custom human trajectories",
            "Override sampled actions with explicit actors, prompts and waypoints.",
        ),
        json_field(
            "/human_motion/trajectories",
            "Actor trajectories JSON",
            "Array of actor_id, prompt and frame-indexed waypoints; [] uses sampled prompts.",
        ),
    ]);
}

fn furnishings(state: &EditorState, v: &mut Vec<Item>) {
    v.extend([
        section(
            "people.furnishings",
            "Furnishing motion",
            "Chairs, doors, coverings, fans and portable items. Independent of human models.",
        ),
        toggle(
            "@indoor_motion",
            "Animate furnishings",
            "Generate furniture motion on Apply. Travel, rotation and selection are adjustable below.",
        ),
    ]);
    if !state.draft["indoor_motion"].is_object() {
        return;
    }
    v.push(num(
        "/indoor_motion/max_mechanisms",
        "Mechanism limit",
        1.,
        128.,
        1.,
        "Maximum independently moving mechanisms in one room. A cart and its load count as one.",
    ));
    v.push(section(
        "people.motion-selection",
        "Which furnishings move",
        "Selection probabilities for objects and people on installed supports.",
    ));
    for (key, label) in [
        ("chair_fraction", "Moving chairs"),
        ("supported_person_fraction", "Seated and exercising people"),
        ("door_fraction", "Room and elevator doors"),
        ("cabinet_fraction", "Cabinets, drawers & lockers"),
        ("window_sash_fraction", "Opening and closing window sashes"),
        ("covering_fraction", "Moving blinds & curtains"),
        ("teaching_board_fraction", "Folding teaching-board wings"),
        ("projection_screen_fraction", "Operating projection screens"),
        ("fan_fraction", "Spinning ceiling fans"),
        ("desk_fan_fraction", "Spinning desk fans"),
        ("appliance_fraction", "Opening appliances"),
        ("washer_spin_fraction", "Spinning washer baskets"),
        ("prop_fraction", "Moving portable items"),
        ("cart_fraction", "Moving carts"),
    ] {
        v.push(num(
            &format!("/indoor_motion/{key}"),
            label,
            0.,
            1.,
            0.01,
            "Selection probability; constrained motions shorten or swivel.",
        ));
    }
    v.push(num(
        "/indoor_motion/prop_pickup_fraction", "Lift loose items", 0., 1., 0.01,
        "Chance that a selected handheld item lifts and settles once. At zero, loose items slide or turn on their support.",
    ));
    v.push(num(
        "/indoor_motion/covering_return_fraction", "Window covering return", 0., 1., 0.01,
        "Chance that an operated blind, curtain or projection screen pauses and retraces its admitted draw.",
    ));
    v.push(num(
        "/indoor_motion/reposition_return_fraction", "Return after repositioning", 0., 1., 0.01,
        "Chance a moving chair, cart or sliding item pauses and returns along its cleared path. Riders and cargo follow.",
    ));
    v.push(num(
        "/indoor_motion/operation_return_fraction", "Pause and return", 0., 1., 0.01,
        "Chance that an operated door, drawer, lid, window sash or board wing pauses and returns during the clip.",
    ));
    v.push(section(
        "people.motion-travel",
        "Travel & rotation limits",
        "Chairs and carts try other directions or turn in place when their requested path is blocked.",
    ));
    for (key, label, max, step) in [
        ("chair_travel_m", "Chair travel (m)", 1.5, 0.05),
        ("chair_swivel_degrees", "Chair swivel (degrees)", 120., 5.),
        ("prop_lift_m", "Pickup height (m)", 0.45, 0.01),
        ("prop_travel_m", "Portable item travel (m)", 0.75, 0.01),
        (
            "prop_rotation_degrees",
            "Portable item rotation (degrees)",
            180.,
            5.,
        ),
        ("cart_travel_m", "Cart travel (m)", 2., 0.05),
    ] {
        v.push(num(&format!("/indoor_motion/{key}"), label, 0., max, step,
            "Shorter paths and other headings are tried when blocked. Connected cables stay attached."));
    }
    v.push(section(
        "people.appearance-motion",
        "Screens & lighting",
        "Seeded changes shared by all views at the same instant.",
    ));
    v.push(num(
        "/indoor_motion/screen_change_fraction",
        "Screen page changes",
        0.,
        1.,
        0.01,
        "Chance of changing content at each opportunity on a powered screen. Zero keeps every page fixed.",
    ));
    v.push(num(
        "/indoor_motion/screen_followup_fraction",
        "Extra TV and laptop updates",
        0.,
        1.,
        0.01,
        "Share of TVs and laptops offered a second opportunity. Each opportunity uses the page-change probability, with time to read between changes.",
    ));
    v.push(num(
        "/indoor_motion/light_change_fraction",
        "Switching & dimming lights",
        0.,
        1.,
        0.01,
        "Chance per ceiling circuit or powered lamp of switching or dimming. Some return to their initial brightness.",
    ));
    v.push(section(
        "people.fans",
        "Fan & washer speed",
        "Revolutions across the shared timeline; playback speed determines real-time speed.",
    ));
    for (key, index, label) in [
        ("fan_turns", 0, "Minimum fan turns"),
        ("fan_turns", 1, "Maximum fan turns"),
        ("washer_spin_turns", 0, "Minimum washer turns"),
        ("washer_spin_turns", 1, "Maximum washer turns"),
    ] {
        v.push(num(
            &format!("/indoor_motion/{key}/{index}"),
            label,
            0.,
            120.,
            0.25,
            "Minimum must not exceed maximum; zero maximum disables spinning.",
        ));
    }
}
