@elif(STANDARD_MATERIAL_OCCLUSION_UV_B && VERTEX_UVS_A) {
                let floor_tag = mesh[in.instance_index].tag;
                let installed = (floor_tag & 0xffffff00u) == ZV_FLOOR_TAG;
                let span = f32(max(floor_tag & 255u, 1u));
                // Use the unwrapped metre chart, not the stock texture repeat.
                // Keep implicit derivatives outside all per-fragment branches.
                let address = select(coords, vec2(0.5) + in.uv / span, installed);
                let finish = textureSampleBias(texture, sampler_, address, bias.mip_bias);
                if (installed) {
                    diffuse_occlusion *= floor_occlusion;
                    // The underside and the structural edges share the slab.
                    if (in.world_normal.y > 0.999) {
                        let factors = (finish.gba * 255.0 - vec3(128.0)) / vec3(256.0, 1024.0, 512.0);
                        let pigment = vec3(1.0 + factors.x) + vec3(factors.y, 0.0, -factors.y);
                        let base = pbr_input.material.base_color;
                        pbr_input.material.base_color = vec4(min(base.rgb * pigment, vec3(1.0)), base.a);
                        let r = pbr_input.material.perceptual_roughness;
                        let adjustment = factors.z * min(1.0, 3.0 * r);
                        pbr_input.material.perceptual_roughness = saturate(r + adjustment);
                    }
                } else {
                    diffuse_occlusion *= finish.r;
                }
            }
