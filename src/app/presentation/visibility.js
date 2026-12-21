// A background page can be suspended between two animation frames. Record
// both edges here, even when Winit never gets a turn while the tab is hidden.
let since, elapsed = 0, listening = false;

function observe(now) {
    if (since !== undefined) elapsed += Math.max(0, now - since);
    since = document.hidden ? now : undefined;
}

export function takeHiddenMillis() {
    if (typeof document === 'undefined') return 0;
    if (!listening) {
        document.addEventListener('visibilitychange', () => observe(performance.now()));
        listening = true;
    }
    observe(performance.now());
    const delta = elapsed;
    elapsed = 0;
    return delta;
}
