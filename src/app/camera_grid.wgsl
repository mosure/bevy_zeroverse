// RGBA32Float capture targets are not filterable on every WebGPU adapter.
// Work in display-linear color and composite a partially covered fisheye disk
// with straight alpha only after integrating its premultiplied radiance.
@group(1) @binding(0) var captured: texture_2d<f32>;
struct DisplaySettings {
    filter_rgb: u32,
    headroom: f32,
}
@group(1) @binding(1) var<uniform> settings: DisplaySettings;

// The current panel limit may be much lower than its rated peak. Keep
// midtones linear, then approach the peak smoothly without clipping RGB
// channels independently. Explicit curves and unmetered displays pass through.
fn present_color(sum: vec4<f32>, area: f32) -> vec4<f32> {
    var rgb = sum.rgb / max(sum.a, 1e-12);
    let limit = settings.headroom;
    if limit >= 1.0 {
        let peak = max(max(rgb.r, rgb.g), rgb.b);
        let knee = min(0.74 * limit, 0.6 + 0.2 * limit);
        if peak > knee {
            let span = limit - knee;
            let excess = peak - knee;
            rgb *= (knee + span * (excess / (span + excess))) / peak;
        }
    }
    return vec4<f32>(rgb, sum.a / area);
}

fn load_color(p: vec2<i32>, size: vec2<i32>) -> vec4<f32> {
    let c = textureLoad(captured, clamp(p, vec2<i32>(0), size - vec2<i32>(1)), 0);
    return vec4<f32>(c.rgb * c.a, c.a);
}

@fragment
fn fragment(
    @location(0) uv: vec2<f32>,
    @location(4) @interpolate(flat) tile: vec2<f32>,
) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(captured));
    // The panel, grid dimensions and window can all change independently
    // of camera calibration. Fit every exposure with one scale on both axes
    // and let the opaque grid background fill the unused part of the tile.
    let extent = vec2<f32>(size);
    let ratio = extent / max(tile, vec2<f32>(1.0));
    let span_px = tile * max(ratio.x, ratio.y);
    let center = (uv - 0.5) * span_px + 0.5 * extent;
    let width = max(fwidth(center), vec2<f32>(1.0));
    if any(center < vec2<f32>(0.0)) || any(center >= extent) {
        return vec4<f32>(0.0);
    }
    if settings.filter_rgb == 0u {
        return textureLoad(captured, clamp(vec2<i32>(floor(center)), vec2<i32>(0), size - vec2<i32>(1)), 0);
    }
    // A magnified pixel covers a unit-width box. Its exact area weights
    // are bilinear, including along the alpha edge of a fisheye disk.
    if all(width == vec2<f32>(1.0)) {
        let position = center - vec2<f32>(0.5);
        let base = vec2<i32>(floor(position));
        let t = fract(position);
        let top = mix(load_color(base, size), load_color(base + vec2<i32>(1, 0), size), t.x);
        let bottom = mix(load_color(base + vec2<i32>(0, 1), size), load_color(base + vec2<i32>(1, 1), size), t.x);
        return present_color(mix(top, bottom, t.y), 1.0);
    }
    let lo = center - 0.5 * width;
    let hi = center + 0.5 * width;
    let first = vec2<i32>(floor(lo));
    let span = vec2<i32>(ceil(hi)) - first;
    // Exact texel coverage through 12 taps per axis. Bound the cost of
    // exceptionally small thumbnails by stratifying the entire footprint.
    let taps = min(span, vec2<i32>(12));
    var sum = vec4<f32>(0.0);
    for (var y = 0; y < taps.y; y++) {
        let y0 = max(lo.y, f32(first.y + y * span.y / taps.y));
        let y1 = min(hi.y, f32(first.y + (y+1) * span.y / taps.y));
        for (var x = 0; x < taps.x; x++) {
            let x0 = max(lo.x, f32(first.x + x * span.x / taps.x));
            let x1 = min(hi.x, f32(first.x + (x+1) * span.x / taps.x));
            let p = vec2<i32>(floor(0.5 * vec2<f32>(x0+x1, y0+y1)));
            sum += (x1-x0) * (y1-y0) * load_color(p, size);
        }
    }
    return present_color(sum, width.x * width.y);
}
