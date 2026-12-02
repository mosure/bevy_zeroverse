use super::super::distribution_preview::SensorPlot;
use super::*;
use crate::render::sensor::SensorEffect;

const BASE: &str = "/indoor_appearance/sensor";
const FOCUS: &str = "/indoor_appearance/sensor/depth_of_field";

fn preview(plot: SensorPlot) -> Item {
    Item::SensorDistribution(plot)
}

fn curve(path: &str, label: &str, preference: &str) -> [Item; 2] {
    [
        num(
            &format!("{path}/bias"),
            preference,
            -1.,
            1.,
            0.01,
            "Move the median toward the lower or upper end of the range.",
        ),
        num(
            &format!("{path}/spread"),
            &format!("{label} variation"),
            0.,
            1.,
            0.01,
            "Zero fixes the median. One samples the entire range.",
        ),
    ]
}

pub(super) fn controls(state: &EditorState) -> Vec<Item> {
    let mut items = vec![
        section(
            "appearance.sensor",
            "Capture-camera optics",
            "RGB augmentation is sampled per logical camera. Capture requests can keep individual exposures clean.",
        ),
        num(
            &format!("{BASE}/probability"),
            "Affected cameras",
            0., 1., 0.01,
            "Chance that a camera enters the RGB augmentation sampler.",
        ),
        num(
            &format!("{FOCUS}/probability"),
            "Depth-of-field share",
            0., 1., 0.01,
            "Fraction of selected cameras that sample a finite aperture.",
        ),
        toggle(
            &format!("{FOCUS}/combine_with_uniform_blur"),
            "Allow both blur types",
            "Also sample frame-wide blur for cameras with depth of field.",
        ),
        text(
            &format!("{BASE}/seed_offset"),
            "Sensor seed offset",
            "Resample camera optics while preserving the room and camera rig.",
        ),
        preview(SensorPlot::Mix),
        section(
            "appearance.focus",
            "Depth of field & bokeh",
            "Focus and aperture stay fixed on the camera. The preview shows focus distance for a room pinhole camera.",
        ),
        num(
            &format!("{FOCUS}/focus_distance_m/0"),
            "Nearest focus (m)",
            0.25, 100., 0.05,
            "Lower bound on focus distance.",
        ),
        num(
            &format!("{FOCUS}/focus_distance_m/1"),
            "Farthest focus (m)",
            0.25, 100., 0.05,
            "Upper bound on focus distance. Equal endpoints lock focus.",
        ),
    ];
    items.extend(curve(
        &format!("{FOCUS}/focus_curve"),
        "Focus",
        "Focus preference · near / far",
    ));
    items.push(preview(SensorPlot::Focus));
    items.extend([
        num(
            &format!("{FOCUS}/f_number/0"),
            "Widest aperture (f-number)",
            1.,
            32.,
            0.1,
            "Lower f-numbers give shallower depth of field.",
        ),
        num(
            &format!("{FOCUS}/f_number/1"),
            "Smallest aperture (f-number)",
            1.,
            32.,
            0.1,
            "Equal endpoints lock the aperture.",
        ),
    ]);
    items.extend(curve(
        &format!("{FOCUS}/aperture_curve"),
        "Aperture",
        "Aperture preference · wide / narrow",
    ));
    items.push(preview(SensorPlot::Aperture));
    items.push(toggle(
        "@custom_sensor_size",
        "Override physical sensor size",
        "By default the sensor format is sampled according to lens and mount.",
    ));
    if state
        .draft
        .pointer(&format!("{FOCUS}/sensor_short_edge_mm"))
        .is_some_and(Value::is_array)
    {
        for (index, label) in [
            "Minimum sensor short edge (mm)",
            "Maximum sensor short edge (mm)",
        ]
        .into_iter()
        .enumerate()
        {
            items.push(num(
                &format!("{FOCUS}/sensor_short_edge_mm/{index}"),
                label,
                2.,
                54.,
                0.1,
                "Equal endpoints select a fixed physical sensor format.",
            ));
        }
    }
    for (effect, id, name, ceiling, help) in [
        (
            SensorEffect::Blur,
            "appearance.blur",
            "Frame-wide blur",
            "Uniform blur strength",
            "A centered directional or elliptical blur applies across the frame.",
        ),
        (
            SensorEffect::Smudge,
            "appearance.smudge",
            "Lens smudges",
            "Smudge strength",
            "A local oily patch scatters light across its sampled footprint.",
        ),
        (
            SensorEffect::Flare,
            "appearance.flare",
            "Highlight flare",
            "Flare strength",
            "Visible bright sources can produce a tinted lens ghost.",
        ),
        (
            SensorEffect::Noise,
            "appearance.noise",
            "Sensor noise",
            "Noise strength",
            "Shot and read noise change with capture time.",
        ),
    ] {
        let key = effect.key();
        let path = format!("{BASE}/sampling/{key}");
        items.extend([
            section(id, name, help),
            num(
                &format!("{path}/probability"),
                "Effect probability",
                0.,
                1.,
                0.01,
                if effect == SensorEffect::Blur {
                    "Chance among cameras eligible for frame-wide blur."
                } else {
                    "Chance among cameras selected for RGB augmentation."
                },
            ),
            num(
                &format!("{BASE}/{key}"),
                ceiling,
                0.,
                1.,
                0.01,
                "Scale the strength range. Zero disables this effect.",
            ),
        ]);
        items.extend(curve(
            &format!("{path}/strength"),
            "Strength",
            "Strength preference · subtle / strong",
        ));
        items.push(preview(SensorPlot::Strength(effect)));
    }
    items
}
