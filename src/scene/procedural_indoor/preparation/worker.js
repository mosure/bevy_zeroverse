// The script is bundled alongside its matching wasm-bindgen glue. The compiled
// WebAssembly.Module is structured-cloned once per worker, without a second fetch,
// SharedArrayBuffer, cross-origin isolation, canvas or graphics context.
let worker, active, idle, initialized = false, unavailable = false;
let serial = 0;
const queue = [];

// The Studio room deadline also stops while the tab is hidden. A frozen
// worker may deliver its result after a timer that was due during suspension.
function arm(ticket) {
    if (globalThis.document?.hidden || ticket.timeout !== undefined) return;
    ticket.started = performance.now();
    ticket.timeout = setTimeout(() => {
        if (active !== ticket) return;
        stop();
        complete(ticket, false, new DOMException('Preparation worker timed out', 'TimeoutError'));
    }, ticket.remaining);
}
globalThis.document?.addEventListener('visibilitychange', () => {
    if (!active) return;
    if (!document.hidden) {
        arm(active);
    } else if (active.timeout !== undefined) {
        clearTimeout(active.timeout);
        active.timeout = undefined;
        active.remaining = Math.max(0, active.remaining - (performance.now() - active.started));
    }
});

function stop() {
    clearTimeout(idle);
    worker?.terminate();
    worker = undefined;
    initialized = false;
}
function complete(ticket, success, value) {
    if (active !== ticket) return;
    clearTimeout(ticket.timeout);
    active = undefined;
    ticket.done = true;
    if (success) ticket.resolve(value);
    else ticket.reject(value);
    dispatch();
}
function failed(ticket, message, setup) {
    // Missing module-worker support or blocked glue needs the local fallback.
    // A trap in a running worker must not disable workers for later rooms.
    unavailable = setup;
    stop();
    complete(ticket, false, new DOMException(message, setup ? 'NotSupportedError' : 'OperationError'));
}
function dispatch() {
    if (active) return;
    clearTimeout(idle);
    if (!queue.length) {
        // Release the separate wasm heap when automation stops.
        idle = setTimeout(stop, 15000);
        return;
    }
    const ticket = active = queue.shift();
    try {
        if (unavailable) throw Error('Preparation worker unavailable');
        if (!worker) {
            const url = new URL(import.meta.url);
            url.searchParams.set('zeroverse-preparation', '1');
            worker = new Worker(url, {type: 'module', name: 'Zeroverse scene preparation'});
            worker.postMessage({glue: globalThis.zeroverseViewerModule, module: ticket.module});
        }
        const owner = worker;
        worker.onmessage = ({data}) => {
            if (active !== ticket) return;
            if (data?.ready) {
                initialized = true;
            } else if (data?.id != null && data.id !== ticket.id) {
                // Even a duplicate reply from this same worker cannot
                // satisfy a subsequent job that reuses its message port.
                return;
            } else if (data?.id == null) {
                failed(ticket, 'Missing preparation job ID', !initialized);
            } else if (data?.error != null) {
                failed(ticket, data.error, !initialized);
            } else if (data?.result == null) {
                failed(ticket, 'Missing preparation result', false);
            } else {
                complete(ticket, true, data.result);
            }
        };
        worker.onmessageerror = worker.onerror = event => {
            if (worker !== owner) return;
            event.preventDefault();
            if (!active) return stop();
            if (active !== ticket) return;
            failed(ticket, event.message || 'Preparation worker failed', !initialized);
        };
        arm(ticket);
        const buffers = (Array.isArray(ticket.data) ? ticket.data : [ticket.data]).map(a => a.buffer);
        worker.postMessage({id: ticket.id, operation: ticket.operation, data: ticket.data}, buffers);
    } catch (error) {
        failed(ticket, String(error), !initialized);
    }
}

export function studioWorkerEnabled() {
    return !unavailable && !!globalThis.zeroverseViewerModule && typeof Worker === 'function';
}
export function startStudioJob(module, operation, data) {
    if (!studioWorkerEnabled()) return null;
    const ticket = {module, operation, data, id: ++serial, remaining: 60000};
    ticket.promise = new Promise((resolve, reject) => Object.assign(ticket, {resolve, reject}));
    queue.push(ticket);
    dispatch();
    return ticket;
}
export function studioJobResult(ticket) { return ticket.promise; }
export function cancelStudioJob(ticket) {
    if (ticket.done) return;
    if (active === ticket) {
        stop();
        complete(ticket, false, Error('Preparation cancelled'));
    } else {
        const index = queue.indexOf(ticket);
        if (index !== -1) queue.splice(index, 1);
        ticket.done = true;
        ticket.reject(Error('Preparation cancelled'));
    }
}
// Only the entry script installs the dispatcher. Importing the viewer glue also
// imports the unqualified copy of this module into the same worker.
if (typeof document === 'undefined' && new URL(import.meta.url).searchParams.has('zeroverse-preparation')) {
    let ready;
    globalThis.onmessage = async ({data}) => {
        if (data.module) {
            ready = import(data.glue).then(api => {
                api.initSync({module: data.module});
                globalThis.postMessage({ready: true});
                return api;
            });
            // Defer failure delivery until the corresponding job is received.
            ready.catch(() => {});
            return;
        }
        try {
            const api = await ready;
            let result;
            switch (data.operation) {
                case 'rig': result = api.zeroversePlaceRoomRig(data.data); break;
                case 'plan': result = api.zeroversePlanRoom(data.data); break;
                case 'materialMaps': result = api.zeroverseMaterialMaps(data.data); break;
                case 'probeTree': result = api.zeroverseProbeTree(data.data); break;
                case 'tangents': {
                    const inputs = data.data;
                    if (!inputs.length || inputs.length % 4) throw Error('Invalid tangent batch');
                    result = [];
                    // Never weld vertices across distinct parts. Return one
                    // plane per mesh in the order used to reserve its handle.
                    for (let i = 0; i < inputs.length; i += 4) {
                        result.push(api.zeroverseMeshTangents(
                            inputs[i], inputs[i+1], inputs[i+2], inputs[i+3]));
                    }
                    break;
                }
                default: throw Error('Unknown Studio worker operation');
            }
            const transfers = Array.isArray(result) ? result.map(plane => plane.buffer) : [result.buffer];
            globalThis.postMessage({id: data.id, result}, transfers);
        } catch (e) {
            globalThis.postMessage({id: data.id, error: String(e)});
        }
    };
}
