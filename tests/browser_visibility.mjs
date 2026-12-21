import assert from "node:assert/strict";
import test from "node:test";

async function fixture(t, hidden) {
    let now = 0;
    t.mock.method(performance, "now", () => now);
    globalThis.document = Object.assign(new EventTarget(), {hidden});
    t.after(() => { delete globalThis.document; });
    const {takeHiddenMillis} = await import(
        "../src/app/presentation/visibility.js?" + encodeURIComponent(t.name)
    );
    const at = ms => {
        now = ms;
        return takeHiddenMillis();
    };
    const change = (ms, hidden) => {
        now = ms;
        document.hidden = hidden;
        document.dispatchEvent(new Event("visibilitychange"));
    };
    return {at, change};
}

test("a page can hide and resume without receiving any animation frame", async t => {
    const {at, change} = await fixture(t, false);
    assert.equal(at(1000), 0);
    change(2000, true);
    change(19000, false);
    assert.equal(at(19400), 17000);
    assert.equal(at(19500), 0);
});

test("initial suspension, background frames and multiple transitions count once", async t => {
    const {at, change} = await fixture(t, true);
    assert.equal(at(500), 0);
    assert.equal(at(700), 200);
    change(800, true);
    assert.equal(at(900), 200);
    change(1000, false);
    change(1200, true);
    change(1500, false);
    assert.equal(at(2000), 400);
    assert.equal(at(2100), 0);
});
