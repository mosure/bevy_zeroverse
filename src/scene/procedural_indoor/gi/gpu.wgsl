struct Params { resolution:vec4<u32>, table_offsets:vec4<u32>, budget:vec4<u32>, sun_direction:vec4<f32>, sun:vec4<f32>, sky:vec4<f32>, rotation:vec4<f32>, batch:vec4<u32> }
struct Node {lo:vec3<f32>,index:u32,hi:vec3<f32>,tag:u32}
const LEAF_BIT: u32 = 0x80000000u;
struct Material {
    albedo_offset_u: vec4<f32>, emission_offset_v: vec4<f32>,
    uv_columns: vec4<f32>, base_map: vec2<u32>, emission_map: vec2<u32>,
}
struct Light {direction:vec4<f32>,position_range:vec4<f32>,color_candela:vec4<f32>,spot:vec4<u32>}
@group(0) @binding(0) var<uniform> params:Params;
@group(0) @binding(1) var<storage,read> triangles:array<vec4<u32>>;
@group(0) @binding(2) var<storage,read> nodes:array<Node>;
@group(0) @binding(3) var<storage,read> materials:array<Material>;
@group(0) @binding(4) var<storage,read> texels:array<vec4<f32>>;
@group(0) @binding(5) var<storage,read> lights:array<Light>;
@group(0) @binding(6) var<storage,read> origins:array<vec4<u32>>;
@group(0) @binding(7) var output:texture_storage_3d<rgba16float,write>;
@group(0) @binding(8) var<storage,read_write> moments:array<vec4<f32>>;
const PI:f32=3.141592653589793;

// Same hemispherical texel grid and linear interpolation as SkyField::radiance.
fn exterior_sky(d: vec3<f32>) -> vec3<f32> {
    let size = u32(params.sky.w);
    if size == 0u { return params.sky.xyz; }
    let p = d.xz / max(abs(d.x) + max(d.y, 0.0) + abs(d.z), 1e-8);
    let grid = saturate(0.5 + 0.5 * vec2(p.x + p.y, p.x - p.y)) * f32(size - 1u);
    let lo = vec2<u32>(floor(grid));
    let hi = min(lo + 1u, vec2(size - 1u));
    let f = fract(grid);
    return mix(mix(texels[lo.y * size + lo.x].rgb, texels[lo.y * size + hi.x].rgb, f.x),
               mix(texels[hi.y * size + lo.x].rgb, texels[hi.y * size + hi.x].rgb, f.x), f.y);
}

// Mirror the image sampler for the downsampled diffuse map. Size is also the
// sentinel for a border tap. The hot repeated-map path keeps its vector lookup.
fn texel_axis(value: f32, mode: u32, size: u32) -> u32 {
    if mode == 0u { return u32(fract(value) * f32(size)) % size; }
    if mode == 3u && (value < 0.0 || value >= 1.0) { return size; }
    var coordinate = clamp(value, 0.0, 1.0);
    if mode == 2u { coordinate = 1.0 - abs(fract(value * 0.5) * 2.0 - 1.0); }
    return min(u32(coordinate * f32(size)), size - 1u);
}
fn transport_texel(map: vec2<u32>, uv: vec2<f32>) -> vec3<f32> {
    let size = map.y >> 5u;
    let address = map.y & 31u;
    var pixel: vec2<u32>;
    if address == 0u {
        pixel = vec2<u32>(fract(uv) * f32(size)) % vec2(size);
    } else {
        pixel = vec2(texel_axis(uv.x, address & 3u, size), texel_axis(uv.y, (address >> 2u) & 3u, size));
        if any(pixel == vec2(size)) { return vec3(f32((address >> 4u) & 1u)); }
    }
    return texels[map.x + pixel.y * size + pixel.x].xyz;
}
fn random(state:ptr<function,u32>)->f32 {
    *state=*state*747796405u+2891336453u;
    let shift=((*state>>28u)+4u);
    let word=((*state>>shift)^*state)*277803737u;
    return f32(((word>>22u)^word)>>8u)/16777216.0;
}
struct Hit {index:u32,distance:f32,u:f32,v:f32}
fn triangle_word(offset:u32, i:u32)->u32 {
    return triangles[offset + i / 4u][i % 4u];
}
// Two consecutive UV triangles occupy three vec4s. Only a textured hit reads
// its chart. The same barycentric operation order is used at both alignments.
fn hit_uv(hit:Hit, tag:u32)->vec2<f32> {
    let rank_bits=params.table_offsets.w;
    var index=tag & ((1u << rank_bits)-1u);
    if params.table_offsets.y!=params.table_offsets.z {
        index+=triangle_word(params.table_offsets.y,hit.index >> rank_bits);
    }
    let at=params.table_offsets.z + (index * 3u) / 2u;
    let a=bitcast<vec4<f32>>(triangles[at]);
    let b=bitcast<vec4<f32>>(triangles[at+1u]);
    let odd=(index & 1u)!=0u;
    let uv0=select(a.xy,a.zw,odd);
    let uv1=select(a.zw,b.xy,odd);
    let uv2=select(b.xy,b.zw,odd);
    return uv0*(1.0-hit.u-hit.v)+uv1*hit.u+uv2*hit.v;
}
struct ShadingSurface { material:Material, uv:vec2<f32> }
fn shading_surface(hit:Hit)->ShadingSurface {
    if params.table_offsets.w==0u {
        let at=params.table_offsets.x+2u*hit.index;
        let a=bitcast<vec4<f32>>(triangles[at]);
        let b=bitcast<vec4<f32>>(triangles[at+1u]);
        return ShadingSurface(materials[u32(b.z)], a.xy*(1.0-hit.u-hit.v)+a.zw*hit.u+b.xy*hit.v);
    }
    let tag=triangle_word(params.table_offsets.x,hit.index);
    let material=materials[tag >> params.table_offsets.w];
    var uv=vec2<f32>(0.0);
    if material.base_map.y!=0u || material.emission_map.y!=0u {
        uv=hit_uv(hit,tag);
    }
    return ShadingSurface(material,uv);
}
fn intersect(origin:vec3<f32>,direction:vec3<f32>,limit:f32,any_hit:bool)->Hit {
    var result=Hit(0xffffffffu,limit,0.0,0.0);
    var stack:array<u32,64>; stack[0]=0u; var count=1u;
    // Avoid 0*infinity at slab boundaries and preserve signed reciprocals.
    let inverse=select(vec3(1.0),sign(direction),abs(direction)>vec3(1e-15))/max(abs(direction),vec3(1e-15));
    loop {
        if count==0u {break;}
        count-=1u; let index=stack[count]; let node=nodes[index];
        let a=(node.lo.xyz-origin)*inverse; let b=(node.hi.xyz-origin)*inverse;
        let near=min(a,b); let far=max(a,b);
        if max(max(near.x,near.y),max(near.z,0.0))>min(min(far.x,far.y),min(far.z,result.distance)) {continue;}
        if (node.tag & LEAF_BIT)==0u {
            let positive=direction[node.tag]>=0.0;
            stack[count]=select(index+1u,node.index,positive);
            stack[count+1u]=select(node.index,index+1u,positive);
            count+=2u;
        } else {
            let end=node.index+(node.tag & ~LEAF_BIT);
            for(var i=node.index;i<end;i+=1u) {
                let base=i*3u;let a=bitcast<vec3<f32>>(triangles[base].xyz);let ab=bitcast<vec3<f32>>(triangles[base+1u].xyz);let ac=bitcast<vec3<f32>>(triangles[base+2u].xyz);
                let p=cross(direction,ac); let det=dot(ab,p);
                if abs(det)<1e-9 {continue;}
                let inv=1.0/det;let t=origin-a;
                let u=dot(t,p)*inv; if u<0.0 || u>1.0 {continue;}
                let q=cross(t,ab);let v=dot(direction,q)*inv;
                if v<0.0 || u+v>1.0 {continue;}
                let distance=dot(ac,q)*inv;
                if distance>0.0002 && distance<result.distance {
                    result=Hit(i,distance,u,v);if any_hit {return result;}
                }
            }
        }
    }
    return result;
}

fn direct(position:vec3<f32>,normal:vec3<f32>)->vec3<f32> {
    var result=vec3(0.0);let origin=position+normal*0.003;
    let sun_cosine=max(dot(normal,params.sun_direction.xyz),0.0);
    if sun_cosine>0.0 && intersect(origin,params.sun_direction.xyz,1000.0,true).index==0xffffffffu {
        result+=params.sun.xyz*sun_cosine;
    }
    for(var i=0u;i<params.budget.w;i+=1u) {
        let source=lights[i];let delta=source.position_range.xyz-position;
        let d2=dot(delta,delta);let distance=sqrt(d2);let direction=delta/distance;
        let cosine=max(dot(normal,direction),0.0);
        if cosine<=0.0 || distance>=source.position_range.w {continue;}
        var spot=1.0;
        if source.spot.x!=0u {let s=clamp((-dot(direction,source.direction.xyz)-bitcast<f32>(source.spot.z))/(bitcast<f32>(source.spot.y)-bitcast<f32>(source.spot.z)),0.0,1.0);spot=s*s;}
        if spot<=0.0 || intersect(origin,direction,max(distance-0.01,0.0),true).index!=0xffffffffu {continue;}
        let range2=source.position_range.w*source.position_range.w;let dr=d2/range2;
        let edge=max(1.0-dr*dr,0.0);let attenuation=edge*edge/max(d2,0.0001);
        result+=source.color_candela.xyz*(source.color_candela.w*cosine*spot*attenuation);
    }
    return result;
}

fn radiance(start:vec3<f32>,initial:vec3<f32>,state:ptr<function,u32>)->vec3<f32> {
    var origin=start;var direction=initial;var throughput=vec3(1.0);var result=vec3(0.0);
    for(var bounce=0u;bounce<params.budget.y;bounce+=1u) {
        let hit=intersect(origin,direction,1000.0,false);
        if hit.index==0xffffffffu {if direction.y>0.0 {result+=throughput*exterior_sky(direction);}return result;}
        let base=hit.index*3u;
        let n=bitcast<vec3<f32>>(vec3(triangles[base].w,triangles[base+1u].w,triangles[base+2u].w));
        let normal=select(n,-n,dot(n,direction)>0.0);
        let position=origin+direction*hit.distance;
        let surface=shading_surface(hit);
        let material=surface.material;
        var albedo=material.albedo_offset_u.xyz;
        var emission=material.emission_offset_v.xyz;
        if material.base_map.y!=0u || material.emission_map.y!=0u {
            let basis = mat2x2<f32>(material.uv_columns.xy, material.uv_columns.zw);
            let offset = vec2(material.albedo_offset_u.w, material.emission_offset_v.w);
            let chart = basis * surface.uv + offset;
            var base_texel = vec3(1.0);
            if material.base_map.y!=0u {
                base_texel = transport_texel(material.base_map, chart);
                albedo *= base_texel;
            }
            if material.emission_map.y!=0u {
                if all(material.base_map==material.emission_map) {
                    emission *= base_texel;
                } else {
                    emission *= transport_texel(material.emission_map, chart);
                }
            }
        }
        result+=throughput*(emission+albedo*direct(position,normal)/PI);
        throughput*=albedo;if max(max(throughput.x,throughput.y),throughput.z)<0.001 {return result;}
        origin=position+normal*0.003;
        let tangent=normalize(cross(normal,select(vec3(0.0,1.0,0.0),vec3(1.0,0.0,0.0),abs(normal.y)>0.9)));
        let bitangent=cross(normal,tangent);let u=random(state);let angle=random(state)*2.0*PI;
        let r=sqrt(u);direction=tangent*(r*cos(angle))+bitangent*(r*sin(angle))+normal*sqrt(1.0-u);
    }
    // Match the CPU transport. Test visibility to the sky from the last
    // diffuse vertex without shading another surface or resampling its lights.
    if params.budget.y > 0u && direction.y > 0.0 {
        if intersect(origin, direction, 1000.0, true).index == 0xffffffffu {
            result += throughput * exterior_sky(direction);
        }
    }
    return result;
}

var<workgroup> sums:array<vec4<f32>,384>;
@compute @workgroup_size(64)
fn bake(@builtin(workgroup_id) group:vec3<u32>,@builtin(local_invocation_index) lane:u32) {
    let source = params.batch.x + group.x;
    let probe = origins[params.resolution.w + source / 4u][source % 4u];
    let origin=bitcast<vec3<f32>>(origins[probe].xyz);
    var coefficients:array<vec4<f32>,6>;
    var phase_state=params.budget.z ^ (probe*7919u) ^ 0x9e3779b9u;
    let phase=random(&phase_state)*2.0*PI;
    // One transport path per lane. The last block may be partial,
    // but every lane participates in the same reduction.
    let sample = params.batch.y + lane;
    if sample < params.budget.x {
        var state=phase_state ^ (sample*0x85ebca6bu);
        let y=1.0-2.0*(f32(sample)+0.5)/f32(params.budget.x);
        let phi=f32(sample)*2.3999631+phase;let r=sqrt(max(1.0-y*y,0.0));
        let direction=vec3(r*cos(phi),y,r*sin(phi));
        let light=radiance(origin,direction,&state)*(4.0/f32(params.budget.x));
        let q=params.rotation;let world=direction+2.0*cross(q.xyz,cross(q.xyz,direction)+q.w*direction);
        for(var axis=0u;axis<3u;axis+=1u) {
            let face=axis*2u+select(0u,1u,world[axis]<0.0);
            let value=light*abs(world[axis]);
            coefficients[face]+=vec4(value,dot(value,value));
        }
    }
    for(var face=0u;face<6u;face+=1u) {sums[face*64u+lane]=coefficients[face];}
    workgroupBarrier();
    for(var stride=32u;stride>0u;stride/=2u) {
        if lane<stride {for(var face=0u;face<6u;face+=1u) {sums[face*64u+lane]+=sums[face*64u+lane+stride];}}
        workgroupBarrier();
    }
    if lane<6u {
        let index = probe * 6u + lane;
        var sum = sums[lane * 64u];
        // Each dispatch has one writer per (probe, face). Preserve raw
        // second moments until the final block, then publish variance.
        if params.batch.y != 0u { sum += moments[index]; }
        if params.batch.y + 64u >= params.budget.x {
            let n = f32(params.budget.x);
            sum.w = max((n * sum.w - dot(sum.xyz, sum.xyz)) / (n - 1.0), 0.0);
        }
        moments[index] = sum;
    }
}

// Visibility is precomputed for each positive cardinal edge on the same transport
// geometry. Keep the raw lobe estimates immutable during this one-ring gather.
@compute @workgroup_size(8, 6)
fn resolve(@builtin(global_invocation_id) id:vec3<u32>) {
    let packed = params.resolution.w + id.x / 4u;
    if packed >= arrayLength(&origins) { return; }
    let probe = origins[packed][id.x % 4u];
    if probe == 0xffffffffu { return; }
    let n = params.resolution.xyz;
    let face = id.y;
    let center = moments[probe * 6u + face];
    let links = origins[probe].w >> 16u;
    let strides = vec3(1u, n.x, n.x * n.y);
    var flux = vec3(0.0);
    let degree = countOneBits(links);
    for (var edge = 0u; edge < 6u; edge += 1u) {
        if (links & (1u << edge)) == 0u { continue; }
        let stride = strides[edge / 2u];
        let neighbour = select(probe + stride, probe - stride, (edge & 1u) != 0u);
        let other = moments[neighbour * 6u + face];
        let delta = other.xyz - center.xyz;
        let difference = dot(delta, delta);
        let threshold = 9.0 * (center.w + other.w);
        if difference < threshold {
            let confidence = 1.0 - difference / threshold;
            let other_degree = countOneBits(origins[neighbour].w >> 16u);
            let spatial = 0.85 / f32(max(degree, other_degree));
            flux += delta * (spatial * confidence * confidence);
        }
    }
    let value = vec4(center.xyz + flux, 1.0);
    let lobe_offset = vec3(0u, (face % 2u) * n.y, (face / 2u) * n.z);
    var slot = probe;
    loop {
        let p = vec3(slot % n.x, (slot / n.x) % n.y, slot / (n.x * n.y));
        textureStore(output, vec3<i32>(p + lobe_offset), value);
        slot = origins[slot].w & 0xffffu;
        if slot == 0xffffu { break; }
    }
}
