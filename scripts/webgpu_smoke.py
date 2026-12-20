"""Browser instrumentation and Studio layout shared by the packaged WebGPU tests."""


def chromium_options(*, software=False, vulkan=False, headless=False):
    flags = ['--enable-unsafe-webgpu', '--ignore-gpu-blocklist', '--disable-dev-shm-usage']
    if software or vulkan:
        flags += ['--enable-gpu', '--use-gpu-in-tests', '--use-gl=angle',
                  '--enable-features=Vulkan', '--disable-vulkan-surface']
        if software:
            flags += ['--use-angle=swiftshader', '--use-vulkan=swiftshader', '--enable-unsafe-swiftshader']
        else:
            flags += ['--use-angle=vulkan']
    return dict(args=flags, headless=software or headless)


GPU_HOOK = """window.submissions=0;window.errors=[];window.pipelines=0;
window.lastPipeline=performance.now();
window.canvasFrames=0;
const acquire=GPUCanvasContext.prototype.getCurrentTexture;
GPUCanvasContext.prototype.getCurrentTexture=function(){
    window.canvasFrames++;
    return acquire.call(this);
};
const request=GPUAdapter.prototype.requestDevice;
GPUAdapter.prototype.requestDevice=async function(options){
    const d=await request.call(this,options);
    d.addEventListener('uncapturederror',e=>{if(window.errors.length<32)window.errors.push(e.error.message);});
    d.lost.then(i=>window.errors.push('DEVICE_LOST '+i.message));
    const create=d.createRenderPipeline.bind(d);
    d.createRenderPipeline=function(x){window.pipelines++;window.lastPipeline=performance.now();return create(x);};
    const submit=d.queue.submit.bind(d.queue);
    d.queue.submit=function(c){window.submissions++;return submit(c);};
    window.waitForGpu=()=>d.queue.onSubmittedWorkDone();return d;};"""
GPU_INFO = '({submissions:window.submissions,errors:window.errors,pipelines:window.pipelines,pipeline_idle_ms:performance.now()-window.lastPipeline})'


def studio_viewport(rgb):
    """Expanded Studio chrome at device scale one (src/app/editor/shell.rs)."""
    height, width = rgb.shape[:2]
    assert height > 96 and width > 380, "Studio viewport is covered"
    return rgb[54:-42, 380:, :3]


def capture_tile(viewport, index, aspect, *, rows=2, columns=2, border=10):
    """Interior of a centered, aspect-fitted capture. Excludes letterboxing."""
    row, column = divmod(index, columns)
    h, w = viewport.shape[:2]
    cell_h, cell_w = h / rows, w / columns
    width = min(cell_w, cell_h * aspect)
    height = width / aspect
    assert 0 <= row < rows and min(width, height) > 2 * border
    x, y = (column + .5) * cell_w, (row + .5) * cell_h
    return viewport[round(y - height / 2) + border:round(y + height / 2) - border,
                    round(x - width / 2) + border:round(x + width / 2) - border]


async def wait_frames(page, count=3):
    # A rendered frame can contain many GPU submissions.
    end = await page.evaluate('window.canvasFrames') + count
    await page.wait_for_function('n => window.canvasFrames >= n', arg=end, timeout=15000)


async def studio_click(page, x, y):
    # The canvas samples input in the engine loop. Allow time for hit testing
    # and a pressed and released frame between consecutive clicks.
    await page.mouse.move(x, y)
    await wait_frames(page, 2)
    await page.mouse.down()
    await wait_frames(page)
    await page.mouse.up()
    await wait_frames(page, 5)


async def find_setting(page, name):
    await studio_click(page, 174, 278)
    await page.keyboard.type(name, delay=65)
    await wait_frames(page, 5)
    await studio_click(page, 195, 315)
