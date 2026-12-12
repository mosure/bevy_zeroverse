@group(0) @binding(0) var atlas: texture_2d<f32>;
@group(0) @binding(1) var glyph_sampler: sampler;
struct VertexOut {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv: vec2<f32>,
}
@vertex fn vertex(@location(0) p: vec2<f32>, @location(1) color: vec4<f32>, @location(2) uv: vec2<f32>) -> VertexOut {
    return VertexOut(vec4<f32>(p, 0.0, 1.0), color, uv);
}
@fragment fn fragment(v: VertexOut) -> @location(0) vec4<f32> {
    let coverage = select(textureSample(atlas, glyph_sampler, v.uv).r, 1.0, v.uv.x < 0.0);
    return vec4<f32>(v.color.rgb, v.color.a * coverage);
}
