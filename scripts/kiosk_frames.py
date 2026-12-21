"""Bounded native viewport sampling and anomaly snapshots for soak_kiosk.py."""
import math


class Frames:
    def __init__(self):
        self.previous = self.before = None
        self.first = self.changed = None
        self.samples = self.flat = self.flashes = 0
        self.longest_gap = 0.

    def observe(self, t, pixels):
        """Use a small signed RGB raster and monotonic wall time in seconds."""
        import numpy as np
        previous = self.previous
        delta = float(np.abs(pixels - previous).mean()) if previous is not None else 0.
        # The startup clear is (6, 7, 8) on a black X display. A letterbox
        # or a partially occupied tile can include both colors. Still flag
        # this state if it ever returns during playback.
        flat = int(pixels.max()) <= 8 or all(
            int(np.ptp(channel)) < 4 for channel in pixels.transpose(2, 0, 1)
        )
        if self.first is None and not flat:
            self.first = self.changed = t
        gap = 0. if self.changed is None else t - self.changed
        if self.first is not None:
            self.longest_gap = max(gap, self.longest_gap)
            self.flat += int(flat)
            if delta:
                self.changed = t

        # Flag a one-sample excursion followed by a return to the old
        # pixels. A cut to a different room alone should not trigger it.
        flash = 0.
        if self.before is not None and delta > 0:
            transient = np.minimum(np.abs(previous - self.before), np.abs(previous - pixels))
            flash = float(np.maximum(0, transient - np.abs(pixels - self.before)).mean())
            if flash > 8:
                self.flashes += 1
        self.before, self.previous = previous, pixels
        self.samples += 1
        return dict(t=round(t, 3), gap=round(gap, 3), mean=round(float(pixels.mean()), 3),
                    sd=round(float(pixels.std()), 3), flat=flat, delta=round(delta, 4),
                    previous_flash=round(flash, 3))

    def summary(self):
        return dict(samples=self.samples, first_picture_s=self.first,
                    max_unchanged_s=self.longest_gap, flat_samples_after_start=self.flat,
                    possible_flashes=self.flashes)


def sample_pixels(frame, probe):
    """Exclude moving controls or the X display's border from the motion test."""
    import numpy as np
    from PIL import Image

    x, y, right, bottom = probe
    size = frame.width, frame.height
    box = (x * size[0], y * size[1], right * size[0], bottom * size[1])
    return np.asarray(frame.resize((240, 135), Image.Resampling.BILINEAR, box=box),
                      dtype=np.int16)


class Probes:
    """Measure each rectangle on the same screenshot and monotonic clock."""

    def __init__(self, primary, tiles):
        self.primary = primary
        self.frames = Frames()
        self.tiles = [(rect, Frames()) for rect in tiles]

    @property
    def samples(self):
        return self.frames.samples

    def observe(self, t, frame):
        row = self.frames.observe(t, sample_pixels(frame, self.primary))
        if self.tiles:
            row['tiles'] = [state.observe(t, sample_pixels(frame, rect)) for rect, state in self.tiles]
        return row

    def summary(self):
        result = self.frames.summary()
        if self.tiles:
            result['tiles'] = [dict(rect=rect, **state.summary()) for rect, state in self.tiles]
        return result


class Snapshots:
    """Spread ordinary samples over the run and save context around anomalies."""

    def __init__(self, args):
        self.folder = args.output / 'frames'
        self.folder.mkdir()
        self.limit = args.max_snapshots
        # Frequent camera motion can exhaust a multi-hour run's entire
        # image budget in minutes. Keep slots for later transient events.
        every_frame = self.limit * args.period >= args.seconds
        reserve = 0 if every_frame else min(256, self.limit // 4)
        self.ordinary = self.limit - reserve
        self.spacing = 0 if every_frame else args.seconds / max(1, self.ordinary)
        self.interval = args.snapshot_every
        self.count = 0
        self.last = -math.inf
        self.before = self.previous = None

    def record(self, index, frame, row):
        from PIL import Image
        if self.count >= self.limit:
            return
        size = (640, max(1, round(640 * frame.height / frame.width)))
        t = row['t']
        path = None
        regions = (row, *row.get('tiles', []))
        flash = any(region['previous_flash'] > 8 for region in regions)
        blank = any(region['flat'] and region['delta'] > 0 for region in regions)
        if flash and self.before is not None:
            strip = Image.new('RGB', (3 * size[0], size[1]))
            for i, image in enumerate((self.before, self.previous, frame)):
                strip.paste(image.resize(size), (size[0] * i, 0))
            path = self.folder / f'{index - 1:07d}-flash.png'
            strip.save(path)
        elif (blank or
              (not row['flat'] and self.ordinary > 0 and t - self.last >= self.spacing
               and (t - self.last >= self.interval or row['delta'] > 8))):
            path = self.folder / f'{index:07d}.png'
            frame.resize(size).save(path)
            if not blank:
                self.ordinary -= 1
                self.last = t
        if path is not None:
            row['snapshot'] = path.name
            self.count += 1
        self.before, self.previous = self.previous, frame
