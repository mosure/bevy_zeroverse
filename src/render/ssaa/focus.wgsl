// The loader specializes depth reads for the sample count of the optical attachment.
struct Focus {
    lens: Lens,
    faces: array<mat4x4<f32>, 5>,
    regions: array<vec4<f32>, 5>,
    optics: vec4<f32>, // physical near, face scale, inverse focus distance, max radius
    gains: vec4<f32>, // horizontal/vertical CoC gains and SSAA factor
    disk: array<vec4<f32>, 8>,
}
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var<uniform> p: Focus;
@group(0) @binding(2) var front: SOURCE_DEPTH;
@group(0) @binding(3) var right: SOURCE_DEPTH;
@group(0) @binding(4) var left: SOURCE_DEPTH;
@group(0) @binding(5) var top: SOURCE_DEPTH;
@group(0) @binding(6) var bottom: SOURCE_DEPTH;
@group(1) @binding(0) var frame: texture_2d<f32>;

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

@fragment
fn prepare_focus(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let base = area_average(image, vec2<i32>(pos.xy), u32(p.gains.z));
    if base.a <= 0.0 { return vec4<f32>(0.0); }
    let inv = inverse_distance(pos.xy);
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

fn blur_axes(inv: f32) -> vec2<f32> {
    let axes = p.gains.xy * abs(inv - p.optics.z);
    return axes * min(1.0, p.optics.w / max(1e-8, max(axes.x, axes.y)));
}

fn aperture_texel(q: vec2<i32>, distance: f32, inv: f32, tolerance: f32, size: vec2<i32>) -> vec4<f32> {
    if any(q < vec2<i32>(0)) || any(q >= size) { return vec4<f32>(0.0); }
    let tap = textureLoad(frame, q, 0);
    let info = surface_info(tap.a);
    let other = info.x;
    if other < 0.0 { return vec4<f32>(0.0); }
    let dz = other - inv;
    var weight = 1.0;
    if dz > tolerance {
        // A nearer occluder can contribute only inside its own footprint.
        let axes = blur_axes(other);
        weight = smoothstep(distance - 0.5, distance + 0.5, max(axes.x, axes.y));
    }
    // A farther visible surface can soften this defocused silhouette from
    // either side of the focal plane. Vetoing it leaves a hard cutout when
    // both objects are in the defocused background.
    return (info.y * weight) * vec4<f32>(tap.rgb, 1.0);
}

// Three texels give a continuous reconstruction across pixel boundaries. Test
// depth before interpolation and alternate diagonals to avoid a shared skew.
fn aperture_tap(pos: vec2<f32>, offset: vec2<f32>, inv: f32, tolerance: f32, size: vec2<i32>) -> vec4<f32> {
    let subpixel = pos - 0.5 + offset;
    let origin = vec2<i32>(floor(subpixel));
    let flip = ((origin.x ^ origin.y) & 1) != 0;
    let dx = select(1, -1, flip);
    let q = origin + vec2<i32>(select(0, 1, flip), 0);
    let frac = fract(subpixel);
    let f = vec2<f32>(select(frac.x, 1.0 - frac.x, flip), frac.y);
    let mid = select(vec2<i32>(0, 1), vec2<i32>(dx, 0), f.x >= f.y);
    let distance = length(offset);
    return (1.0 - max(f.x, f.y)) * aperture_texel(q, distance, inv, tolerance, size)
        + abs(f.x - f.y) * aperture_texel(q + mid, distance, inv, tolerance, size)
        + min(f.x, f.y) * aperture_texel(q + vec2<i32>(dx, 1), distance, inv, tolerance, size);
}

fn aperture_pair(pos: vec2<f32>, axes: vec2<f32>, pair: vec4<f32>, inv: f32, tolerance: f32, size: vec2<i32>) -> vec4<f32> {
    return aperture_tap(pos, pair.xy * axes, inv, tolerance, size)
        + aperture_tap(pos, pair.zw * axes, inv, tolerance, size);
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
    var sum = base * clamp(3.0 / (extent * extent), 0.03, 1.0);
    let tolerance = 0.015 * max(inv, 0.1);
    sum += aperture_pair(pos.xy, axes, p.disk[2], inv, tolerance, size);
    sum += aperture_pair(pos.xy, axes, p.disk[6], inv, tolerance, size);
    if extent > 1.0 {
        sum += smoothstep(1.0, 2.0, extent) * (
            aperture_pair(pos.xy, axes, p.disk[0], inv, tolerance, size)
            + aperture_pair(pos.xy, axes, p.disk[7], inv, tolerance, size));
    }
    if extent > 3.0 {
        sum += smoothstep(3.0, 5.0, extent) * (
            aperture_pair(pos.xy, axes, p.disk[3], inv, tolerance, size)
            + aperture_pair(pos.xy, axes, p.disk[5], inv, tolerance, size));
    }
    let rgb = mix(base.rgb, sum.rgb / max(sum.a, 1e-8) * base.a, smoothstep(0.5, 1.5, extent));
    return vec4<f32>(rgb, base.a);
}
