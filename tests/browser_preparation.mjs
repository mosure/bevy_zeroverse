import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const source = await readFile(new URL(
    "../src/scene/procedural_indoor/preparation/worker.js", import.meta.url,
));

async function fixture(t) {
    t.mock.timers.enable({apis: ["setTimeout"]});
    let now = 0;
    t.mock.method(performance, "now", () => now);
    globalThis.document = new EventTarget();
    const hide = hidden => {
        document.hidden = hidden;
        document.dispatchEvent(new Event("visibilitychange"));
    };
    const tick = ms => {
        now += ms;
        t.mock.timers.tick(ms);
    };
    const workers = [];
    globalThis.zeroverseViewerModule = "https://example.invalid/viewer.js";
    globalThis.Worker = class {
        constructor(url) {
            assert.equal(url.searchParams.get("zeroverse-preparation"), "1");
            workers.push(this);
        }
        postMessage(data) {
            if (data.operation) {
                this.operation = data.operation;
                this.id = data.id;
            }
        }
        terminate() { this.stopped = true; }
        send(data) { this.onmessage({data: {id: this.id, ...data}}); }
    };
    t.after(() => {
        delete globalThis.Worker;
        delete globalThis.document;
        delete globalThis.zeroverseViewerModule;
    });
    // Each import owns a separate worker, queue and availability flag.
    const api = await import("data:text/javascript;base64," + source.toString("base64")
        + "#" + encodeURIComponent(t.name));
    const start = operation => api.startStudioJob({}, operation, new Uint8Array([1]));
    return {workers, api, start, hide, tick};
}

test("worker initialization failure selects the local fallback once", async t => {
    const {workers, api, start} = await fixture(t);
    const job = start("plan");
    workers[0].send({error: "glue blocked"});
    await assert.rejects(api.studioJobResult(job), {name: "NotSupportedError"});
    assert.equal(workers[0].stopped, true);
    assert.equal(api.studioWorkerEnabled(), false);
    assert.equal(start("plan"), null);
});

test("a trapping room retires just its worker and keeps queued jobs isolated", async t => {
    const {workers, api, start} = await fixture(t);
    const failed = start("plan");
    const next = start("rig");
    const old = workers[0];
    old.send({ready: true});
    assert.equal(failed.done, undefined);
    old.send({error: "unreachable"});
    await assert.rejects(api.studioJobResult(failed), {name: "OperationError"});
    assert.equal(api.studioWorkerEnabled(), true);
    assert.equal(old.stopped, true);
    assert.equal(workers[1].operation, "rig");
    old.send({result: "stale"});
    workers[1].send({ready: true});
    workers[1].send({result: "new"});
    assert.equal(await api.studioJobResult(next), "new");
    t.mock.timers.tick(15_000);
    assert.equal(workers[1].stopped, true);
});

test("missing replies, cancellation and timeouts cannot commit stale work", async t => {
    const {workers, api, start} = await fixture(t);
    const incomplete = start("plan");
    workers[0].send({ready: true});
    workers[0].send({});
    await assert.rejects(api.studioJobResult(incomplete), {name: "OperationError"});

    const slow = start("plan");
    const cancelled = start("rig");
    const fresh = start("plan");
    api.cancelStudioJob(cancelled);
    await assert.rejects(api.studioJobResult(cancelled), /cancelled/);
    t.mock.timers.tick(60_000);
    await assert.rejects(api.studioJobResult(slow), {name: "TimeoutError"});
    assert.equal(workers[1].stopped, true);
    workers[1].send({result: "late"});
    api.cancelStudioJob(fresh);
    await assert.rejects(api.studioJobResult(fresh), /cancelled/);
    assert.equal(workers[2].stopped, true);
    assert.equal(api.studioWorkerEnabled(), true);
});

test("worker timeout charges only visible time without granting a new deadline", async t => {
    const {workers, api, start, hide, tick} = await fixture(t);
    const first = start("plan");
    workers[0].send({ready: true});
    tick(11_000);
    hide(true);
    tick(75_000);
    assert.equal(first.done, undefined);
    hide(false);
    tick(48_999);
    assert.equal(first.done, undefined);
    tick(1);
    await assert.rejects(api.studioJobResult(first), {name: "TimeoutError"});

    hide(true);
    const second = start("plan");
    tick(90_000);
    hide(false);
    workers[1].send({ready: true});
    workers[1].send({result: "recovered"});
    assert.equal(await api.studioJobResult(second), "recovered");
});

test("reusing a worker rejects stale replies and retires an idle crash", async t => {
    const {workers, api, start} = await fixture(t);
    const first = start("plan");
    const old = workers[0];
    old.send({ready: true});
    old.send({result: "first"});
    assert.equal(await api.studioJobResult(first), "first");
    const second = start("rig");
    assert.equal(workers.length, 1);
    old.send({id: first.id, result: "late"});
    assert.equal(second.done, undefined);
    old.send({result: "second"});
    assert.equal(await api.studioJobResult(second), "second");
    old.onerror(new Event("error"));
    assert.equal(old.stopped, true);
    const next = start("rig");
    assert.equal(workers.length, 2);
    workers[1].send({ready: true});
    workers[1].send({result: "fresh"});
    assert.equal(await api.studioJobResult(next), "fresh");
});

test("tangent jobs preserve mesh boundaries, order and transferable planes", async t => {
    const replies = [];
    globalThis.postMessage = (message, transfers) => replies.push({message, transfers});
    t.after(() => {
        delete globalThis.postMessage;
        delete globalThis.onmessage;
    });
    const glue = `data:text/javascript,${encodeURIComponent(`
        export function initSync() {}
        export function zeroverseMeshTangents(a, b, c, d) {
            return new Float32Array([a[0], b[0], c[0], d[0]]);
        }
    `)}`;
    await import("../src/scene/procedural_indoor/preparation/worker.js?zeroverse-preparation=1");
    await globalThis.onmessage({data: {module: {}, glue}});
    const data = Array.from({length: 8}, (_, index) => new Float32Array([index]));
    const send = data => globalThis.onmessage({data: {id: 42, operation: "tangents", data}});
    await send(data);
    assert.deepEqual(replies[0].message, {ready: true});
    assert.equal(replies[1].message.id, 42);
    const {message: {result}, transfers} = replies[1];
    assert.deepEqual(result.map(plane => Array.from(plane)), [[0,1,2,3], [4,5,6,7]]);
    assert.equal(transfers.length, 2);
    assert.notEqual(transfers[0], transfers[1]);
    result.forEach((plane, i) => assert.equal(transfers[i], plane.buffer));
    await send(data.slice(1));
    assert.equal(replies[2].message.id, 42);
    assert.match(replies[2].message.error, /Invalid tangent batch/);
});
