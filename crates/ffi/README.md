# bevy_zeroverse python bindings

install `bevy_zeroverse` to your python environment with `pip install ./crates/ffi` (from repository root)

install `bevy_zeroverse_dataloader` to your python environment with `pip install ./crates/ffi/python`


## test

`cargo test -p bevy_zeroverse_ffi --no-default-features`


## Python renderer lifetime

A process owns one renderer configuration. Call `initialize` once and
`shutdown` after the final capture. Calling `initialize()` without arguments
uses a headless 256 × 256 RGB object view and ignores the Python application's
command line. Pass an explicit configuration to select the indoor generator.

```python
import bevy_zeroverse_ffi as zv

cfg = zv.BevyZeroverseConfig()
cfg.editor = False
cfg.headless = True
cfg.image_copiers = True
cfg.scene_type = zv.ZeroverseSceneType.ProceduralIndoor
cfg.indoor_seed = 70
cfg.num_cameras = 2
cfg.width = cfg.height = 256
cfg.playback_mode = zv.PlaybackMode.Still
cfg.playback_steps = 1
cfg.render_modes = [zv.RenderMode.Color, zv.RenderMode.Depth]
zv.initialize(cfg)
try:
    sample = zv.next(indoor_seed=70)
finally:
    zv.shutdown()
views = sample.take_views()
```

Returned samples own their buffers. An indexed capture verifies its seed.
Concurrent requests are serialized. Both `zv.next(timeout_secs=30.5)` and
`BevyZeroverseDataset(..., timeout_secs=30.5)` set a per-capture timeout
in seconds (default 300). It includes queueing after initialization.
`TimeoutError` while queued sends no request. A frame already requested
may finish late. The next call drains it within its own budget.
Use a fresh process to change configuration or start another run.

Native builds use Bevy's multithreaded scheduler by default. When building
with Cargo for a constrained worker, use `--no-default-features --features
extension-module` to disable it. Renderer diagnostics use Bevy's `RUST_LOG`
filter. Importing this extension leaves Python's logging configuration intact.

Run the extension tests from the repository root after installing the module.
They use only the Python standard library and the extension. Set
`BEVY_ZEROVERSE_TEST_RENDERER=1` to include live GPU captures.

```sh
python crates/ffi/python/test_engine.py
BEVY_ZEROVERSE_TEST_RENDERER=1 python crates/ffi/python/test_engine.py
```

## Live PyTorch batches

The dataset maps each indoor index to `indoor_seed + index` modulo 2⁶⁴.
With an ordered batch it can prepare up to `prefetch_indoor` additional
rooms in that batch. Set it to zero to minimize residency. The default is
two and the maximum is four. Shuffling preserves the requested order and
stops lookahead at each gap.

```python
from bevy_zeroverse_dataloader import BevyZeroverseDataset, chunk_collate
from torch.utils.data import DataLoader

with BevyZeroverseDataset(
    editor=False, headless=True, num_cameras=2, width=320, height=240,
    num_samples=8, scene_type="procedural_indoor", indoor_seed=70,
    playback_steps=2, render_modes=["color", "depth", "position"],
) as dataset:
    for batch in DataLoader(dataset, batch_size=2, collate_fn=chunk_collate):
        print(batch["color"].shape)  # [batch, time, camera, height, width, 3]
        valid = batch["position_valid"].bool()
```

For equal-size cameras the live CPU loader packs RGB, depth, normal,
semantic and XYZ directly into writable tensor storage. Each sample owns
its buffers. Fetching another room or closing the renderer leaves earlier
tensors valid. Use the independent `position_valid` hit bit, since zero XYZ
can represent a surface. Mixed-size sensors keep their native extents in
`native_views`. The public `Sample.from_rust` and `View` paths remain
available for processing raw planes yourself.

With PyTorch worker processes, construct the dataset without entering its
context in the parent and use `multiprocessing_context="spawn"` under
`if __name__ == "__main__"`. Each worker creates a renderer and consumes GPU
memory. Start with `num_workers=0` and measure on your target hardware.

### chunked dataloader collate options

Default collate keeps decoded JPEG batches on CPU (GPU decode still occurs, but tensors are moved back):

```python
from bevy_zeroverse_dataloader import ChunkedIteratorDataset
from torch.utils.data import DataLoader

chunked = ChunkedIteratorDataset("data/zeroverse/cli")
dataloader = DataLoader(chunked, batch_size=2, shuffle=False)

for batch in dataloader:
    assert batch["color"].device.type == "cpu"
```

Recommended best practice for CPU→GPU only: keep JPEG decode outputs on GPU and collate directly to CUDA.
This avoids the extra GPU→CPU hop for batched JPEGs (use `num_workers=0` to keep GPU tensors in-process):

```python
from bevy_zeroverse_dataloader import ChunkedIteratorDataset, chunk_collate
from torch.utils.data import DataLoader

chunked = ChunkedIteratorDataset(
    "data/zeroverse/cli",
    jpeg_device="cuda",
    keep_jpeg_on_device=True,
)
dataloader = DataLoader(
    chunked,
    batch_size=2,
    shuffle=False,
    num_workers=0,
    collate_fn=lambda samples: chunk_collate(samples, device="cuda", non_blocking=True),
)

for batch in dataloader:
    assert batch["color"].is_cuda
```


### macos setup

macos does not support running the generator off main thread. right now, the only way to generate on mac is from rust. e.g.

```bash
cargo run -p bevy_zeroverse_ffi --bin generate -- --help
```

<!-- ```bash
LIBTORCH_PATH=$(python3 -c "import site; print(site.getsitepackages()[0] + '/torch/lib')")
export DYLD_LIBRARY_PATH=$LIBTORCH_PATH:$DYLD_LIBRARY_PATH
``` -->


### windows setup

```bash
export PYO3_PYTHON="/c/Users/{user}/.pyenv/pyenv-win/versions/3.11.7/python.exe"
export PATH="/c/Users/{user}/.pyenv/pyenv-win/versions/3.11.7/libs:$PATH"
```

#### rust-analyzer


```json
...
    "rust-analyzer.server.extraEnv": {
        "CARGO_TARGET_DIR": "target/analyzer",
        "PYO3_PYTHON": "C:\\Users\\{user}\\.pyenv\\pyenv-win\\versions\\3.11.7\\python.exe",
        "LIB": "C:\\Users\\{user}\\.pyenv\\pyenv-win\\versions\\3.11.7\\libs"
    },
...
```
