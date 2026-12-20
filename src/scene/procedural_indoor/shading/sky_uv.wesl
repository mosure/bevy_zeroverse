@if(STANDARD_MATERIAL_EMISSIVE_UV_B)
            var coords = uv_b;
            @else
            let coords = uv;
            @if(!MESHLET_MESH_MATERIAL_PASS && STANDARD_MATERIAL_EMISSIVE_UV_B)
            if (mesh[in.instance_index].tag == 0x5a56534bu) {
                // Interpolating the finite depth proxy and subtracting the eye
                // loses precision as the camera moves. Reconstruct the pixel
                // direction in view space and apply only the camera rotation.
                let model = mesh_functions::get_world_from_local(in.instance_index);
                let viewport_uv = (in.position.xy - view.viewport.xy) / view.viewport.zw;
                let ndc_xy = viewport_uv * vec2(2.0, -2.0) + vec2(-1.0, 1.0);
                let eye_ray = (view.view_from_clip * vec4(ndc_xy, 1.0, 1.0)).xyz;
                let ray = select((view.world_from_view * vec4(eye_ray, 0.0)).xyz,
                                 -pbr_input.V, pbr_input.is_orthographic);
                let local = vec3(dot(model[0].xyz, ray), dot(model[1].xyz, ray), dot(model[2].xyz, ray));
                let p = local.xz / max(abs(local.x) + max(local.y, 0.0) + abs(local.z), 1e-8);
                let uv_sky = 0.5 + 0.5 * vec2(p.x + p.y, p.x - p.y);
                let size = vec2<f32>(textureDimensions(texture, 0));
                coords = (vec2(0.5) + uv_sky * (size - 1.0)) / size;
            }
