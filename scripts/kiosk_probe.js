// Read the presented WebGPU texture in the same task as Bevy's surface draw.
// A screenshot can instead capture a status card. A later upload-only submit
// can arrive after Chrome has already discarded the canvas texture.
const probe = window.kioskProbe = {frames: 0, errors: [], rooms: [], adapter: null};
// Observe the viewer's existing instance. Avoid holding an ArrayBuffer across
// memory.grow or adding a production binding just for the browser test.
let memory;
for (const method of ['instantiate', 'instantiateStreaming']) {
    const instantiate = WebAssembly[method];
    if (instantiate) WebAssembly[method] = async function(...args) {
        const result = await instantiate.apply(this, args);
        const exported = (result.instance ?? result).exports?.memory;
        if (exported) memory = exported;
        return result;
    };
}
let lastFrame, maxGap = 0;
const configure = GPUCanvasContext.prototype.configure;
GPUCanvasContext.prototype.configure = function(config) {
    const d = config.device;
    if (probe.device !== d) {
        probe.device = d;
        probe.adapter = d.adapterInfo?.vendor;
        d.addEventListener('uncapturederror', e => probe.errors.push(e.error.message));
        d.lost.then(info => probe.errors.push('WebGPU device lost: ' + info.message));
    }
    return configure.call(this, {...config, usage:
        (config.usage ?? GPUTextureUsage.RENDER_ATTACHMENT) | GPUTextureUsage.COPY_SRC});
};

// Arm synchronously. A Playwright round trip after the seed log can miss a
// clear or an old texture precisely on the first frame under test.
for (const level of ['log', 'info', 'debug']) {
    const log = console[level];
    console[level] = function(...args) {
        const seed = args.filter(s => typeof s === 'string').join(' ')
            .match(/procedural_indoor seed=(\d+) .* cameras=(\d+)\b/);
        if (seed) {
            probe.rooms.push({seed: seed[1], cameras: Number(seed[2]), samples: []});
        }
        return log.apply(this, args);
    };
}
const submit = GPUQueue.prototype.submit;
GPUQueue.prototype.submit = function(commands) {
    const result = submit.call(this, commands);
    probe.submitted = probe.frames;
    return result;
};
const acquire = GPUCanvasContext.prototype.getCurrentTexture;
GPUCanvasContext.prototype.getCurrentTexture = function() {
    const texture = acquire.call(this);
    const frame = ++probe.frames;
    const room = probe.rooms.at(-1);
    const samples = room?.samples;
    // Measure from the first room draw, excluding cold startup. Reset on the
    // fourth draw so a stall *between* rooms is charged to the next seed.
    const now = performance.now();
    if (lastFrame !== undefined) maxGap = Math.max(maxGap, now - lastFrame);
    if (room || lastFrame !== undefined) lastFrame = now;
    if (samples && samples.length < 4) {
        // Wait for the last submit in this task, including the compositor.
        queueMicrotask(() => {
            if (frame !== probe.frames || frame !== probe.submitted) return;
            const index = samples.push(null) - 1;
            if (index === 3) {
                room.max_acquire_gap_ms = maxGap;
                room.wasm_bytes = memory?.buffer.byteLength;
                maxGap = 0;
            }
            read(texture, probe.device, frame, performance.now(), room.cameras).then(
                pixels => { samples[index] = pixels; },
                error => probe.errors.push(String(error)),
            );
        });
    }
    return texture;
};

async function read(t, d, frame, time, cameras) {
    if (!['bgra8unorm','rgba8unorm','bgra8unorm-srgb','rgba8unorm-srgb'].includes(t.format)) {
        throw Error('Unexpected canvas format ' + t.format);
    }
    const stride = Math.ceil(t.width * 4 / 256) * 256;
    const b = d.createBuffer({size: stride * t.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
    try {
        const e = d.createCommandEncoder({label: 'kiosk pixel readback'});
        e.copyTextureToBuffer({texture: t}, {buffer: b, bytesPerRow: stride}, [t.width, t.height]);
        submit.call(d.queue, [e.finish()]);
        await b.mapAsync(GPUMapMode.READ);
        const bytes = new Uint8Array(b.getMappedRange());
        function sample(col, row, cols, rows) {
            const values = [];
            for (let y = 1; y < 32; y++) for (let x = 1; x < 32; x++) {
                const yPixel = Math.floor((row + y/32)*t.height/rows);
                const xPixel = Math.floor((col + x/32)*t.width/cols);
                const i = yPixel*stride + 4*xPixel;
                values.push(Math.round((bytes[i] + bytes[i+1] + bytes[i+2])/3));
            }
            return values;
        }
        function metrics(values) {
            const sorted = values.slice().sort((a,b) => a-b);
            return {levels: new Set(values).size, contrast: sorted[865] - sorted[96]};
        }
        const values = sample(0, 0, 1, 1);
        const pixels = {frame, seconds: Math.round(time)/1000, ...metrics(values), values};
        if (cameras > 1) {
            // Match CameraGrid's row-major layout. Skip unused trailing
            // cells and check the visible area of each camera independently.
            const rows = Math.ceil(Math.sqrt(cameras));
            const cols = Math.ceil(cameras/rows);
            pixels.tiles = Array.from({length: cameras}, (_, i) =>
                metrics(sample(i % cols, Math.floor(i/cols), cols, rows)));
        }
        return pixels;
    } finally {
        b.destroy();
    }
}
