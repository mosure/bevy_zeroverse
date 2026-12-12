// The loader specializes depth reads for the sample count of the optical attachment.
struct Focus {
    lens: Lens,
    faces: array<mat4x4<f32>, 5>,
    regions: array<vec4<f32>, 5>,
    optics: vec4<f32>, // physical near, face scale, inverse focus distance, max radius
    gains: vec4<f32>, // horizontal/vertical CoC gains SSAA factor and row-sum availability
    bounds: vec4<f32>, // minimum/maximum aperture y, edge pair count
    edges: array<vec4<f32>, 8>, // paired left/right x-intercepts and slopes
}
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var<uniform> p: Focus;
@group(0) @binding(2) var front: SOURCE_DEPTH;
@group(0) @binding(3) var right: SOURCE_DEPTH;
@group(0) @binding(4) var left: SOURCE_DEPTH;
@group(0) @binding(5) var top: SOURCE_DEPTH;
@group(0) @binding(6) var bottom: SOURCE_DEPTH;
@group(1) @binding(0) var frame: texture_2d<f32>;
@group(1) @binding(1) var row_prefixes: texture_2d<f32>;

fn depth_value(tex: SOURCE_DEPTH, coord: vec2<i32>) -> f32 {
    let xy = clamp(coord, vec2<i32>(0), vec2<i32>(textureDimensions(tex)) - 1);
    LOAD_REVERSE_Z
}

fn inverse_distance(pixel: vec2<f32>) -> f32 {
    let near = p.optics.x;
    // Reverse-Z clear is zero, exactly the reciprocal distance of the sky.
    if p.lens.sensor.w == 0.0 {
        return depth_value(front, vec2<i32>(pixel * p.gains.z)) / near;
    }
    let dir = ray(p.lens, pixel);
    if dir.w == 0.0 { return -1.0; }
    let a = abs(dir.xyz);
    var face = 0u;
    if p.lens.domain.x > 0.7853981633974483 {
        if a.x >= max(a.y, a.z) { face = select(2u, 1u, dir.x > 0.0); }
        else if a.y >= a.z { face = select(4u, 3u, dir.y > 0.0); }
    }
    let local = (p.faces[face] * vec4<f32>(dir.xyz, 0.0)).xyz;
    let forward = -local.z;
    let uv = local.xy / forward * vec2<f32>(0.5, -0.5) * p.optics.y + 0.5;
    let xy = vec2<i32>(floor(uv * f32(textureDimensions(front).x) - p.regions[face].xy));
    var z: f32;
    switch face {
        case 0u: { z = depth_value(front, xy); }
        case 1u: { z = depth_value(right, xy); }
        case 2u: { z = depth_value(left, xy); }
        case 3u: { z = depth_value(top, xy); }
        default: { z = depth_value(bottom, xy); }
    }
    // Convert axial face depth to radial range, including behind the equator.
    return z * forward / near;
}

// RGB covers the complete SSAA box. Associate it with the nearest *covered*
// optical sample, just as the MSAA depth resolve does within each source texel.
// A thin in-focus object can cover any subpixel, including at the fisheye rim.
fn footprint_inverse_distance(pixel: vec2<i32>, factor: u32) -> f32 {
    if factor == 1u { return inverse_distance(vec2<f32>(pixel) + 0.5); }
    let origin = pixel * i32(factor);
    var nearest = -1.0;
    for (var y = 0; y < i32(factor); y++) {
        for (var x = 0; x < i32(factor); x++) {
            let texel = origin + vec2<i32>(x, y);
            if p.lens.sensor.w == 0.0 {
                nearest = max(nearest, depth_value(front, texel));
            } else {
                let logical = (vec2<f32>(texel) + 0.5) / f32(factor);
                nearest = max(nearest, inverse_distance(logical));
            }
        }
    }
    if p.lens.sensor.w == 0.0 { return nearest / p.optics.x; }
    return nearest;
}

@fragment
fn prepare_focus(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let base = area_average(image, vec2<i32>(pos.xy), u32(p.gains.z));
    if base.a <= 0.0 { return vec4<f32>(0.0); }
    let inv = footprint_inverse_distance(vec2<i32>(pos.xy), u32(p.gains.z));
    // The low mantissa byte carries coverage. Offset range so sky and invalid
    // rays also encode as normal finite floats on devices that flush denormals.
    let coverage = select(clamp(u32(round(base.a * 256.0)), 1u, 254u), 255u, base.a >= 1.0);
    let depth = (bitcast<u32>(clamp(inv, -1.0, 65504.0) + 2.0) + 128u) & 0xffffff00u;
    return vec4<f32>(base.rgb / base.a, bitcast<f32>(depth | coverage));
}

fn surface_info(tag: f32) -> vec2<f32> {
    let bits = bitcast<u32>(tag);
    let coverage = bits & 255u;
    return vec2<f32>(bitcast<f32>(bits & 0xffffff00u) - 2.0,
        select(f32(coverage) / 256.0, 1.0, coverage == 255u));
}

// Prefix sums of opaque color through each consecutive pair of texels,
// restarting every 16 columns. A conservative occluder bound guards each sum.
@fragment
fn summarize_rows(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let y = i32(pos.y);
    let end = 2 * i32(pos.x) + 1;
    if end >= i32(textureDimensions(image).x) { return vec4<f32>(-1.0); }
    var color = vec3<f32>(0.0);
    var nearest = 0.0;
    for (var x = end & ~15; x <= end; x++) {
        let tap = textureLoad(image, vec2<i32>(x, y), 0);
        let info = surface_info(tap.a);
        if info.x < 0.0 || info.y < 1.0 { return vec4<f32>(-1.0); }
        color += tap.rgb;
        nearest = max(nearest, info.x);
    }
    return vec4<f32>(color, nearest);
}

fn blur_axes(inv: f32) -> vec2<f32> {
    let axes = p.gains.xy * abs(inv - p.optics.z);
    return axes * min(1.0, p.optics.w / max(1e-8, max(axes.x, axes.y)));
}

// Intersect two horizontal lines with the actual rotated blade polygon.
fn aperture_chords(y: vec2<f32>, radius_x: f32) -> vec4<f32> {
    var left = vec2<f32>(-1.0);
    var right = vec2<f32>(1.0);
    for (var i = 0u; i < u32(p.bounds.z); i++) {
        let edge = p.edges[i];
        left = max(left, edge.x + edge.y * y);
        right = min(right, edge.z + edge.w * y);
    }
    return vec4<f32>(left, right) * radius_x;
}

fn aperture_texel(pixel: vec2<i32>, delta: vec2<i32>, inv_limit: f32) -> vec4<f32> {
    let tap = textureLoad(frame, pixel + delta, 0);
    let info = surface_info(tap.a);
    if info.x < 0.0 { return vec4<f32>(0.0); }
    var weight = info.y;
    if info.x > inv_limit {
        // A nearer occluder contributes only within its own blur footprint.
        let radius = min(p.optics.w, max(p.gains.x, p.gains.y) * abs(info.x - p.optics.z));
        let distance = length(vec2<f32>(delta));
        weight *= smoothstep(distance - 0.5, distance + 0.5, radius);
    }
    return weight * vec4<f32>(tap.rgb, 1.0);
}

fn whole_row(pixel: vec2<i32>, dy: i32, first: i32, past: i32, inv_limit: f32) -> vec4<f32> {
    var sum = vec4<f32>(0.0);
    var x = first;
    let y = pixel.y + dy;
    while x < past {
        let start = x & ~15;
        let next = min(past, start + 16);
        let p1 = textureLoad(row_prefixes, vec2<i32>((next - 1) / 2, y), 0);
        var rgb = p1.rgb;
        var reusable = p1.a >= 0.0 && p1.a <= inv_limit;
        if reusable && x != start {
            let before = textureLoad(row_prefixes, vec2<i32>((x - 1) / 2, y), 0).rgb;
            rgb -= before;
            // Preserve faint HDR detail following a bright, excluded highlight.
            reusable = all(abs(before) <= 256.0 * max(abs(rgb), vec3<f32>(1e-6)));
        }
        if reusable {
            sum += vec4<f32>(rgb, f32(next - x));
        } else {
            for(var tap_x = x; tap_x < next; tap_x++) {
                sum += aperture_texel(pixel, vec2<i32>(tap_x - pixel.x, dy), inv_limit);
            }
        }
        x = next;
    }
    return sum;
}

@fragment
fn defocus(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(pos.xy);
    let center = textureLoad(frame, pixel, 0);
    let info = surface_info(center.a);
    var base = vec4<f32>(center.rgb, 1.0);
    if info.y < 1.0 || info.x < 0.0 {
        base = area_average(image, pixel, u32(p.gains.z));
        if info.y <= 0.0 || info.x < 0.0 { return base; }
    }
    let inv = info.x;
    let axes = blur_axes(inv);
    let extent = max(axes.x, axes.y);
    if extent < 0.5 { return base; }
    let size = vec2<i32>(textureDimensions(frame));
    let y_range = p.bounds.xy * axes.y;
    let first_y = max(-pixel.y, i32(floor(y_range.x + 0.5)));
    let last_y = min(size.y - 1 - pixel.y, i32(ceil(y_range.y - 0.5)));
    let inv_limit = inv + 0.015 * max(inv, 0.1);
    var sum = vec4<f32>(0.0);
    let indexed = p.gains.w != 0.0 && axes.x >= 6.0;
    for (var dy = first_y; dy <= last_y; dy++) {
        let low = max(f32(dy) - 0.5, y_range.x);
        let high = min(f32(dy) + 0.5, y_range.y);
        let height = high - low;
        // Two-point quadrature within the clipped pixel row. Horizontal
        // overlap is integrated analytically, including fractional end texels.
        let y = 0.5 * (low + high) + vec2<f32>(-0.28867513, 0.28867513) * height;
        let chord = aperture_chords(y / axes.y, axes.x);
        let first_x = max(-pixel.x, i32(floor(min(chord.x, chord.y) + 0.5)));
        let last_x = min(size.x - 1 - pixel.x, i32(ceil(max(chord.z, chord.w) - 0.5)));
        var interior_width = 0;
        var interior_start = 0;
        if indexed {
            let first = max(0, pixel.x + i32(ceil(max(chord.x, chord.y) + 0.5)));
            let past = min(size.x, pixel.x + i32(floor(min(chord.z, chord.w) - 0.5)) + 1);
            let pair_start = (first + 1) & ~1;
            let pair_end = past & ~1;
            if pair_end > pair_start {
                interior_start = pair_start - pixel.x;
                interior_width = pair_end - pair_start;
                sum += height * whole_row(pixel, dy, pair_start, pair_end, inv_limit);
            }
        }
        for (var i = first_x; i <= last_x - interior_width; i++) {
            let dx = i + select(0, interior_width, i >= interior_start);
            let x = f32(dx);
            let overlap = max(vec2<f32>(0.0), min(chord.zw, vec2<f32>(x + 0.5))
                - max(chord.xy, vec2<f32>(x - 0.5)));
            let area = 0.5 * height * (overlap.x + overlap.y);
            sum += area * aperture_texel(pixel, vec2<i32>(dx, dy), inv_limit);
        }
    }
    if sum.a <= 0.0 { return base; }
    return vec4<f32>(sum.rgb * (base.a / sum.a), base.a);
}
