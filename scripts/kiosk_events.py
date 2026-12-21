"""Log events shared by native and browser kiosk qualification."""
import json
import re


def room_failure(message):
    """Include a rejected first request, which has no predecessor to compare."""
    return any(marker in message for marker in (
        "procedural_indoor generation rejected",
        "Studio could not prepare seed",
        "skipping seed",
        "skipping room",
    ))


class Preparations:
    """Successful preparation is independent of a room's first RGB exposure."""

    def __init__(self):
        self.latest = self.root = self.slowest = None
        self.count = self.fallbacks = self.elapsed_ms = 0
        self.staged = self.batches = self.staged_bytes = 0
        self.largest_upload = None
        self.last_skipped = self.previous_skip = None
        self.skipped_by_reason = {}
        self.totals = {}
        self.peaks = {}

    def observe(self, row):
        self.latest = row.get("preparation")
        skipped = row.get("last_skipped")
        # viewer_profile writes immediately when this count changes. A
        # disabled and re-enabled automation session starts counting at 1.
        if skipped and skipped["count"] != self.previous_skip:
            self.skipped(skipped)
        self.previous_skip = skipped and skipped["count"]
        completed = row.get("last_prepared")
        root = row.get("root")
        if root is None or root == self.root or not completed or completed["seed"] != row["seed"]:
            return
        self.root = root
        self.prepared(completed)

    def skipped(self, skipped):
        self.last_skipped = skipped
        reason = skipped["reason"]
        self.skipped_by_reason[reason] = self.skipped_by_reason.get(reason, 0) + 1

    def prepared(self, completed):
        self.count += 1
        self.fallbacks += int(completed["cpu_material_fallback"])
        self.elapsed_ms += completed["elapsed_ms"]
        # Count only background uploads. Older traces and the initial
        # synchronous room have no such measurements.
        batches = completed.get("upload_batches", 0)
        if batches:
            self.staged += 1
            self.batches += batches
            self.staged_bytes += completed["staged_bytes"]
            if self.largest_upload is None or completed["staged_bytes"] > self.largest_upload["bytes"]:
                self.largest_upload = dict(seed=completed["seed"], bytes=completed["staged_bytes"], batches=batches)
        if self.slowest is None or completed["elapsed_ms"] > self.slowest["elapsed_ms"]:
            self.slowest = completed
        for stage, ms in completed["stage_ms"].items():
            self.totals[stage] = self.totals.get(stage, 0) + ms
            if stage not in self.peaks or ms > self.peaks[stage]["ms"]:
                self.peaks[stage] = dict(seed=completed["seed"], ms=ms)

    def summary(self):
        result = dict(completed=self.count, pending=self.latest)
        if self.last_skipped:
            result.update(skipped_by_reason=self.skipped_by_reason, last_skipped=self.last_skipped)
        if self.count:
            result.update(
                cpu_material_fallbacks=self.fallbacks,
                mean_ms=round(self.elapsed_ms / self.count, 2),
                mean_stage_ms={k: round(v / self.count, 2) for k, v in self.totals.items()},
                max_stage_ms=self.peaks,
                longest_completed=self.slowest,
            )
        if self.staged:
            result["staging"] = dict(
                rooms=self.staged,
                batches=self.batches,
                bytes=self.staged_bytes,
                mean_batches_per_room=round(self.batches / self.staged, 2),
                mean_MiB_per_batch=round(self.staged_bytes / self.batches / 2**20, 2),
                largest_room=self.largest_upload,
            )
        return result


class FirstDraws:
    """First RGB submission is separate from installation and scanout."""

    def __init__(self):
        self.first = self.slowest_transition = self.last_failure = None
        self.submitted = self.failed = self.timed_out = self.elapsed_ms = 0
        self.asset_waits = self.pipeline_waits = 0

    def observe(self, event):
        if event["outcome"] != "submitted":
            self.failed += int(event["outcome"] == "failed")
            self.timed_out += int(event["outcome"] == "timed_out")
            self.last_failure = event
            return
        self.submitted += 1
        render = event.get("render") or {}
        self.asset_waits += int(render.get("frames_missing_assets", 0) > 0)
        self.pipeline_waits += int(render.get("frames_waiting_pipelines", 0) > 0)
        if self.first is None:
            self.first = event
            return
        self.elapsed_ms += event["elapsed_ms"]
        if self.slowest_transition is None or event["elapsed_ms"] > self.slowest_transition["elapsed_ms"]:
            self.slowest_transition = event

    def summary(self):
        result = dict(submitted=self.submitted, failed=self.failed, timed_out=self.timed_out,
                      first_submitted=self.first, longest_transition=self.slowest_transition,
                      rooms_waiting_for_assets=self.asset_waits, rooms_waiting_for_pipelines=self.pipeline_waits)
        if self.submitted > 1:
            result["mean_transition_ms"] = round(self.elapsed_ms / (self.submitted - 1), 2)
        if self.last_failure:
            result["last_failure"] = self.last_failure
        return result


def analyze_trace(lines):
    """Count installations separately from actual changes on the display."""
    rooms = restarts = skips = panics = discontinuities = 0
    first = last = None
    preparations = Preparations()
    draws = FirstDraws()
    incomplete = partial_draws = 0
    for line in lines:
        # Dedicated debug events identify one terminal outcome per attempt.
        # The last record of a running or interrupted trace can be partial.
        if match := re.search(r"(Studio prepared|Studio skipped|Kiosk RGB) (\{.*)", line):
            rgb = match[1] == "Kiosk RGB"
            try:
                event, _ = json.JSONDecoder().raw_decode(match[2])
            except json.JSONDecodeError:
                if rgb:
                    partial_draws += 1
                else:
                    incomplete += 1
                continue
            if rgb:
                draws.observe(event)
            elif match[1] == "Studio prepared":
                preparations.prepared(event)
            else:
                preparations.skipped(event)
            continue
        if match := re.search(r"procedural_indoor seed=(\d+) ", line):
            seed = int(match[1])
            if last is not None and seed != (last + 1) % (1 << 64):
                discontinuities += 1
            last = seed
            if first is None:
                first = last
            rooms += 1
        if re.search(r"Kiosk.*\(recovery \d+\)", line):
            restarts += 1
        if "panicked at" in line:
            panics += 1
        if room_failure(line):
            skips += 1
    result = dict(rooms_installed=rooms, first_seed=first, last_seed=last,
                  restart_attempts=restarts, skip_messages=skips, panics=panics,
                  seed_discontinuities=discontinuities)
    if preparations.count or preparations.last_skipped:
        result["preparation"] = preparations.summary()
    if draws.submitted or draws.last_failure:
        result["first_draws"] = draws.summary()
    if partial_draws:
        result["incomplete_draw_events"] = partial_draws
    if incomplete:
        result["incomplete_preparation_events"] = incomplete
    return result
