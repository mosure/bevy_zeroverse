"""CPU-only regressions for truthful, fail-closed benchmark evidence."""
import copy
import json
import pathlib
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import indoor_bench_report as report
import indoor_telemetry as telemetry


def fixture(version=2):
    rows = [dict(index=i, run_id='42-test', pid=42,
                 elapsed_seconds=1., preparation_seconds=.2, capture_seconds=.8,
                 wall_elapsed_seconds=(i+1)*1.1, completed_unix_seconds=1000+(i+1)*1.1,
                 rss_bytes=100+i, staging_bytes=20, views=6,
                 annotation_precision='float32_geometry',
                 heap=dict(live_heap_bytes=40+i, mapped_bytes=20),
                 render_diagnostics={'render/indoor_diffuse_bake/elapsed_gpu':
                                     dict(count=2, sum=10., mean=5., unit='ms')}) for i in range(4)]
    summary = dict(schema_version=version, run_id='42-test', pid=42, scenes=4,
                   warmup_scenes=1, config=dict(num_cameras=3, playback_steps=2),
                   loop_started_unix_seconds=1000., total_wall_seconds=4.5,
                   measured_capture_seconds=3., measured_completed_views=18,
                   scenes_per_second=1., views_per_second=6.)
    if version == 1:
        summary.pop('loop_started_unix_seconds')
        summary.pop('run_id')
        for row in rows:
            for field in ('run_id', 'pid', 'completed_unix_seconds', 'wall_elapsed_seconds'):
                row.pop(field)
    return summary, rows


def nvml_sample(seconds, sm, pid=42):
    return dict(pid=pid, timestamp_us=int(seconds*1e6), sm=sm, memory=sm/2)


def telemetry_fixture():
    times = [1000.6, 1001.4, 1002.6, 1004.5]
    usage = [[nvml_sample(999., 100), nvml_sample(1000.5, 20)],
             [nvml_sample(1001.2, 40)], [nvml_sample(1001.2, 40)],
             [nvml_sample(1003.6, 80)]]
    rows = [dict(pid=42, telemetry_run_id='telemetry-test', elapsed_seconds=i+1.,
                 wall_unix_seconds=t, process_gpu_memory_bytes=50 if i < 3 else None,
                 device_gpu_utilization_percent=75, device_memory_utilization_percent=20,
                 process_utilization=u, process_utilization_status='available',
                 process_utilization_error=None) for i, (t, u) in enumerate(zip(times, usage))]
    summary = dict(schema_version=2, telemetry_run_id='telemetry-test', pid=42,
                   exit_code=0, samples=4, interval_seconds=.5,
                   command_started_unix_seconds=999.9, command_exit_observed_unix_seconds=1004.6)
    return summary, rows


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = pathlib.Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def write(self, summary=None, rows=None, gpu=False):
        if summary is None:
            summary, rows = fixture()
        (self.path/'summary.json').write_text(json.dumps(summary))
        (self.path/'scenes.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        if gpu:
            self.write_telemetry(*telemetry_fixture())

    def write_telemetry(self, summary, rows):
        (self.path/'telemetry_summary.json').write_text(json.dumps(summary))
        (self.path/'telemetry.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))

    def test_verified_v2_and_legacy_identity(self):
        for version in (1, 2):
            self.write(*fixture(version))
            result, _ = report.summarize(self.path)
            self.assertEqual(result['run_identity_verification'], 'unverified_legacy_v1_rows' if version == 1 else 'matching_row_run_id_and_pid')
            self.assertEqual(result['tail_rss_slope_bytes_per_scene'], 1.)
            self.assertEqual(result['gpu_timestamp_spans']['render/indoor_diffuse_bake/elapsed_gpu']['samples'], 6)
            self.assertFalse(result['telemetry']['available'])

    def test_full_width_seed_identity_wraps_and_distinguishes_fixed_rooms(self):
        summary, rows = fixture()
        start = (1 << 64) - 2
        summary['config']['indoor_seed'] = start
        for i, row in enumerate(rows):
            row['seed'] = (start + i) % (1 << 64)
        report.validate_benchmark(summary, rows)
        rows[1]['seed'] = start
        with self.assertRaisesRegex(ValueError, 'seed mismatch at scene 1'):
            report.validate_benchmark(summary, rows)
        summary['fixed_scene'] = True
        for row in rows:
            row['seed'] = start
        report.validate_benchmark(summary, rows)
        for invalid in (1 << 64, -1, True, float(start)):
            summary['config']['indoor_seed'] = invalid
            with self.assertRaisesRegex(ValueError, 'indoor_seed'):
                report.validate_benchmark(summary, rows)

    def test_v3_separates_request_from_async_preparation_and_rejects_invalid_spans(self):
        summary, rows = fixture()
        summary['schema_version'] = 3
        for row in rows:
            row['request_seconds'] = row.pop('preparation_seconds')
            row['preparation_stages'] = {'geometry_seconds': .3, 'materials_seconds': .1}
        self.write(summary, rows)
        result, _ = report.summarize(self.path)
        self.assertAlmostEqual(result['request_seconds_mean'], .2)
        self.assertAlmostEqual(result['preparation_stage_seconds_mean']['geometry_seconds'], .3)
        rows[2]['preparation_stages']['geometry_seconds'] = -1
        self.write(summary, rows)
        with self.assertRaises(ValueError):
            report.summarize(self.path)

    def test_readback_accounts_for_warmup_reuse_and_selected_planes(self):
        summary, rows = fixture()
        for row, total in zip(rows, [18, 42, 66, 90]):
            row.update(allocated_readback_bytes=12, copied_bytes=total)
        self.write(summary, rows)
        result, _ = report.summarize(self.path)
        self.assertEqual(result['host_readback'], {
            'allocated_bytes_min_max': [12, 12],
            'measured_packed_bytes': 72,
            'mean_packed_bytes_per_view': 4.,
        })
        for change in [dict(allocated_readback_bytes=21), dict(allocated_readback_bytes=11),
                       dict(copied_bytes=42), dict(copied_bytes=67), dict(copied_bytes=None)]:
            broken = copy.deepcopy(rows)
            broken[2].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                report.validate_benchmark(summary, broken)
        rows[-1].pop('allocated_readback_bytes')
        with self.assertRaises(ValueError):
            report.validate_benchmark(summary, rows)

    def test_v4_nested_parallel_stages_and_complete_stream_time(self):
        summary, rows = fixture(4)
        summary.update(measured_stream_seconds=3.3, stream_scenes_per_second=3/3.3,
                       stream_views_per_second=18/3.3, stream_housekeeping_seconds=.3)
        for row in rows:
            row['request_seconds'] = row.pop('preparation_seconds')
            row.update(completed_capture_requests=(row['index'] + 1) * 2, updates=2,
                       update_phase_seconds=dict(capture=dict(count=2, sum=.6, max=.4),
                                                 native_readback_poll=dict(count=1, sum=.01, max=.01)),
                       preparation_stages=dict(
                           geometry_seconds=.3, materials_seconds=.4,
                           wall=dict(total_seconds=.5, parallel_assets_seconds=.45, other_seconds=.05),
                           transport_work=dict(triangles=42, probe_nodes=13, emission_seconds=.03),
                           geometry_jobs={k: dict(count=3, sum_seconds=.6, max_seconds=.4)
                                          for k in ('architecture', 'humans', 'objects')}))
        self.write(summary, rows)
        result, _ = report.summarize(self.path)
        means = result['preparation_stage_seconds_mean']
        self.assertAlmostEqual(means['wall.total_seconds'], .5)
        self.assertAlmostEqual(means['geometry_jobs.objects.sum_seconds'], .6)
        self.assertNotIn('transport_work.triangles', means)
        for change in (
            lambda s, r: s.update(stream_views_per_second=6),
            lambda s, r: s.update(stream_housekeeping_seconds=-.01),
            lambda s, r: s.update(measured_stream_seconds=4.4, stream_scenes_per_second=3/4.4,
                                  stream_views_per_second=18/4.4, stream_housekeeping_seconds=1.4),
            lambda s, r: r.update(updates=3),
            lambda s, r: r.update(completed_capture_requests=1),
            lambda s, r: r.update(completed_capture_requests=r['index'] + 1),
            lambda s, r: r['update_phase_seconds']['capture'].update(max=.9),
            lambda s, r: r['preparation_stages']['geometry_jobs']['humans'].update(count=-1),
            lambda s, r: r['preparation_stages']['transport_work'].update(emission_seconds=-.01),
            lambda s, r: r['preparation_stages']['wall'].update(total_seconds=.6),
            lambda s, r: r['preparation_stages']['wall'].update(other_seconds=-.05, total_seconds=.4),
            lambda s, r: r.update(preparation_stages=None),
        ):
            tmp, records = copy.deepcopy((summary, rows))
            change(tmp, records[2])
            with self.assertRaises(ValueError):
                report.validate_benchmark(tmp, records)
        summary.update(fixed_scene=True)
        for row in rows[1:]:
            row['preparation_stages'] = None
        self.write(summary, rows)
        result, _ = report.summarize(self.path)
        self.assertIsNone(result['preparation_stage_seconds_mean'])

    def test_sparse_nvml_is_conditional_and_window_filtered(self):
        self.write(gpu=True)
        result, _ = report.summarize(self.path)
        gpu = result['telemetry']
        self.assertEqual(gpu['duplicate_nvml_samples_removed'], 1)
        self.assertEqual(gpu['nvml_samples_outside_command_bounds_excluded'], 1)
        self.assertAlmostEqual(gpu['whole_command']['process_sm_utilization_reported_sample_mean_percent'], 140/3)
        measured = gpu['measured_scene_window']
        self.assertEqual(measured['process_sm_utilization_reported_sample_mean_percent'], 60.)
        self.assertEqual(measured['process_utilization_reported_samples'], 2)
        self.assertEqual(measured['process_utilization_timestamp_gap_seconds_min_median_max'], [2.4]*3)
        self.assertEqual(measured['polls'], 2)
        self.assertNotIn('process_sm_utilization_mean_percent', gpu)

    def test_reject_mixed_run_identity_and_invalid_counts(self):
        modifications = [
            lambda s, r: r[2].update(run_id='other-run'),
            lambda s, r: r[2].update(pid=43),
            lambda s, r: s.pop('run_id'),
            lambda s, r: r.pop(),
            lambda s, r: r[2].update(index=1),
            lambda s, r: s.update(warmup_scenes=4),
            lambda s, r: r[2].update(views=5),
            lambda s, r: s.update(measured_completed_views=20),
            lambda s, r: s.update(scenes_per_second=2),
            lambda s, r: r[2].update(wall_elapsed_seconds=1),
            lambda s, r: r[2].update(completed_unix_seconds=999),
            lambda s, r: s.update(total_wall_seconds=3),
            lambda s, r: r[2].update(elapsed_seconds=0),
            lambda s, r: r[2].update(capture_seconds=-1),
            lambda s, r: r[2].update(rss_bytes=float('nan')),
            lambda s, r: r[2].update(staging_bytes=-1),
            lambda s, r: r[2].update(annotation_precision='unknown'),
        ]
        for mutate in modifications:
            with self.subTest(mutate=mutate):
                summary, rows = fixture()
                mutate(summary, rows)
                self.write(summary, rows)
                with self.assertRaises((ValueError, KeyError)):
                    report.summarize(self.path)

    def test_repeated_device_clock_readings_are_never_wall_clock_evidence(self):
        self.write(gpu=True)
        summary, rows = telemetry_fixture()
        for i, row in enumerate(rows):
            row['process_utilization'] = [nvml_sample(50., 12 + i)]
        self.write_telemetry(summary, rows)
        result, _ = report.summarize(self.path)
        gpu = result['telemetry']
        self.assertEqual(gpu['nvml_samples_outside_command_bounds_excluded'], 1)
        self.assertEqual(gpu['nvml_readings_outside_command_bounds_excluded'], 4)
        for key in ('whole_command', 'measured_scene_window'):
            self.assertEqual(gpu[key]['process_utilization_reported_samples'], 0)
            self.assertIsNone(gpu[key]['process_sm_utilization_reported_sample_mean_percent'])
            self.assertEqual(gpu[key]['process_gpu_memory_observed_peak_bytes'], 50)

    def test_reject_incomplete_or_mismatched_telemetry(self):
        self.write(gpu=True)
        mutations = [
            lambda s, r: s.update(pid=43),
            lambda s, r: s.update(exit_code=1),
            lambda s, r: s.update(samples=5),
            lambda s, r: r[1].update(pid=43),
            lambda s, r: r[1].update(telemetry_run_id='stale'),
            lambda s, r: r[1]['process_utilization'][0].update(pid=43),
            lambda s, r: r[1]['process_utilization'][0].update(sm=101),
            lambda s, r: r[1]['process_utilization'][0].update(memory=float('inf')),
            lambda s, r: r[2]['process_utilization'][0].update(sm=50),
            lambda s, r: r[2].update(elapsed_seconds=1),
            lambda s, r: r[2].update(process_gpu_memory_bytes=(1 << 64)-1),
            lambda s, r: s.update(command_started_unix_seconds=1002),
            lambda s, r: r[2].update(process_utilization_status='error'),
        ]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                summary, rows = telemetry_fixture()
                mutate(summary, rows)
                self.write_telemetry(summary, rows)
                with self.assertRaises(ValueError):
                    report.summarize(self.path)
        (self.path/'telemetry_summary.json').unlink()
        with self.assertRaisesRegex(ValueError, 'incomplete telemetry'):
            report.summarize(self.path)

    def test_tail_does_not_reach_past_last_50_polls(self):
        polls = [dict(process_gpu_memory_bytes=100)] + [dict(process_gpu_memory_bytes=None) for _ in range(50)]
        result = report.telemetry_statistics(polls, [])
        self.assertEqual(result['process_gpu_memory_observed_peak_bytes'], 100)
        self.assertIsNone(result['process_gpu_memory_tail_min_max_bytes'])
        self.assertEqual(result['tail_known_process_memory_polls'], 0)
        self.assertIsNone(result['process_sm_utilization_reported_sample_mean_percent'])
        self.assertIsNone(report.slope([100]))

    def test_legacy_nvml_parent_pid_is_required(self):
        self.write(*fixture(1))
        summary, rows = telemetry_fixture()
        summary['schema_version'] = 1
        for row in rows:
            for sample in row['process_utilization']:
                sample.pop('pid')
        self.write_telemetry(summary, rows)
        result, _ = report.summarize(self.path)
        self.assertEqual(result['telemetry']['identity_verification'], 'legacy_matching_poll_pid_only')
        self.assertIsNone(result['telemetry']['measured_scene_window'])

    def test_cpu_core_equivalents_use_total_child_cpu_and_command_wall(self):
        self.write(gpu=True)
        summary, rows = telemetry_fixture()
        summary['command_observed_wall_seconds'] = 2.
        summary['child_cpu_usage'] = dict(source='resource.getrusage(RUSAGE_CHILDREN)',
                                          user_seconds=3., system_seconds=2., total_seconds=5.)
        self.write_telemetry(summary, rows)
        result, _ = report.summarize(self.path)
        cpu = result['telemetry']['whole_command']
        self.assertEqual(cpu['child_cpu_total_seconds'], 5.)
        self.assertEqual(cpu['child_cpu_core_equivalent'], 2.5)
        self.assertNotIn('child_cpu_total_seconds', result['telemetry']['measured_scene_window'])
        summary.pop('child_cpu_usage')
        self.assertIsNone(report.child_cpu_statistics(summary)['child_cpu_total_seconds'])
        self.assertIsNone(report.child_cpu_statistics({})['observed_wall_seconds'])

    def test_reject_invalid_cpu_accounting(self):
        cpu = dict(source='resource.getrusage(RUSAGE_CHILDREN)',
                   user_seconds=3., system_seconds=2., total_seconds=5.)
        for mutate in (lambda s: s.update(command_observed_wall_seconds=0),
                       lambda s: s.pop('command_observed_wall_seconds'),
                       lambda s: s['child_cpu_usage'].update(user_seconds=-1),
                       lambda s: s['child_cpu_usage'].update(total_seconds=6),
                       lambda s: s['child_cpu_usage'].update(total_seconds=float('nan')),
                       lambda s: s['child_cpu_usage'].update(source='unknown')):
            summary = dict(command_observed_wall_seconds=2., child_cpu_usage=dict(cpu))
            mutate(summary)
            with self.assertRaises(ValueError):
                report.child_cpu_statistics(summary)

    def test_bad_timestamp_span_rejected(self):
        for field, value in [('unit', 'seconds'), ('count', -1), ('mean', 6.)]:
            summary, rows = fixture()
            rows[1]['render_diagnostics']['render/indoor_diffuse_bake/elapsed_gpu'][field] = value
            self.write(summary, rows)
            with self.assertRaises(ValueError):
                report.summarize(self.path)


class FakeNvml:
    NVML_ERROR_NOT_SUPPORTED = 3
    NVML_ERROR_NOT_FOUND = 6

    class NVMLError(Exception):
        def __init__(self, value):
            self.value = value
            super().__init__(str(value))

    def __init__(self):
        self.calls = []
        self.usage = [SimpleNamespace(pid=42, smUtil=50, memUtil=20, timeStamp=100),
                      SimpleNamespace(pid=99, smUtil=10, memUtil=2, timeStamp=110)]

    def nvmlDeviceGetGraphicsRunningProcesses(self, device):
        return [SimpleNamespace(pid=42, usedGpuMemory=100)]

    def nvmlDeviceGetComputeRunningProcesses(self, device):
        return [SimpleNamespace(pid=42, usedGpuMemory=(1 << 64)-1),
                SimpleNamespace(pid=99, usedGpuMemory=None)]

    def nvmlDeviceGetUtilizationRates(self, device):
        return SimpleNamespace(gpu=60, memory=30)

    def nvmlDeviceGetMemoryInfo(self, device):
        return SimpleNamespace(used=1000)

    def nvmlDeviceGetProcessUtilization(self, device, timestamp):
        self.calls.append(timestamp)
        if isinstance(self.usage, Exception):
            raise self.usage
        return self.usage


class CollectorTests(unittest.TestCase):
    def test_unified_memory_adapter_preserves_pid_allocations_without_a_device_total(self):
        nvml = FakeNvml()
        sampler = telemetry.NvmlSampler(nvml, 'gpu', 0)
        unsupported = nvml.NVMLError(nvml.NVML_ERROR_NOT_SUPPORTED)
        with patch.object(nvml, 'nvmlDeviceGetMemoryInfo', side_effect=unsupported) as query:
            for _ in range(2):
                poll = sampler.measure(42)
                self.assertIsNone(poll['device_memory_bytes'])
                self.assertEqual(poll['process_gpu_memory_bytes'], 100)
            query.assert_called_once_with('gpu')
        self.assertFalse(sampler.device_memory_supported)
        # Other driver errors remain visible to the caller.
        with patch.object(nvml, 'nvmlDeviceGetMemoryInfo', side_effect=nvml.NVMLError(99)):
            with self.assertRaises(nvml.NVMLError):
                telemetry.NvmlSampler(nvml, 'gpu', 0).measure(42)

    def test_pid_cursor_unknown_memory_and_error_recovery(self):
        nvml = FakeNvml()
        sampler = telemetry.NvmlSampler(nvml, 'gpu', 0)
        first = sampler.measure(42)
        self.assertEqual(first['process_gpu_memory_bytes'], 100)
        self.assertIsNone(first['other_processes']['99'])
        self.assertEqual(first['process_utilization'][0]['pid'], 42)
        self.assertEqual(sampler.latest_timestamp, 110)
        nvml.usage = FakeNvml.NVMLError(6)
        missing = sampler.measure(42)
        self.assertEqual(missing['process_utilization_status'], 'no_samples')
        self.assertEqual(missing['process_utilization'], [])
        self.assertIsNone(missing['process_utilization_error'])
        nvml.usage = FakeNvml.NVMLError(3)
        failed = sampler.measure(42)
        self.assertEqual(failed['process_utilization_status'], 'error')
        self.assertIsNone(failed['process_utilization'])
        nvml.usage = []
        recovered = sampler.measure(42)
        self.assertIsNone(recovered['process_utilization_error'])
        self.assertEqual(recovered['process_utilization_status'], 'available')
        self.assertEqual(nvml.calls, [0, 110, 110, 110])
        totals = telemetry.Totals()
        for row in (first, missing, failed, recovered):
            totals.add(row)
        self.assertEqual(totals.samples, 4)
        self.assertEqual(totals.statuses['error'], 1)
        self.assertEqual(totals.peak_memory, 100)
        self.assertFalse(hasattr(totals, 'measurements'))

    def test_child_cpu_delta_subtracts_previous_children_and_is_optional(self):
        usage = iter([SimpleNamespace(ru_utime=101., ru_stime=202.),
                      SimpleNamespace(ru_utime=104., ru_stime=204.)])
        targets = []
        def getrusage(target):
            targets.append(target)
            return next(usage)
        fake = SimpleNamespace(RUSAGE_CHILDREN='children', getrusage=getrusage)
        with patch.object(telemetry, 'resource', fake):
            result = telemetry.child_cpu_delta(telemetry.child_cpu_snapshot(), telemetry.child_cpu_snapshot())
        self.assertEqual(targets, ['children', 'children'])
        self.assertEqual(result['user_seconds'], 3.)
        self.assertEqual(result['system_seconds'], 2.)
        self.assertEqual(result['total_seconds'], 5.)
        with patch.object(telemetry, 'resource', None):
            self.assertIsNone(telemetry.child_cpu_snapshot())
        self.assertIsNone(telemetry.child_cpu_delta(None, None))
        self.assertIsNone(telemetry.child_cpu_delta((1., 2.), None))
        with self.assertRaises(ValueError):
            telemetry.child_cpu_delta((3., 2.), (1., 4.))

    def command_nvml(self, lifecycle):
        nvml = FakeNvml()
        nvml.nvmlInit = lambda: lifecycle.append('init')
        nvml.nvmlShutdown = lambda: lifecycle.append('shutdown')
        nvml.nvmlDeviceGetHandleByIndex = lambda index: 'mock-device'
        nvml.nvmlDeviceGetName = lambda device: 'mock GPU (no hardware calls)'
        nvml.nvmlDeviceGetUUID = lambda device: 'GPU-mock'
        return nvml

    def test_real_cpu_command_with_mocked_nvml_completes_atomically(self):
        lifecycle = []
        nvml = self.command_nvml(lifecycle)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory)
            argv = ['indoor_telemetry.py', '--output', directory, '--interval', '.005',
                    '--baseline-seconds', '0', '--', sys.executable, '-c',
                    'import time; time.sleep(.02)']
            with patch.dict(sys.modules, {'pynvml': nvml}), patch.object(sys, 'argv', argv):
                with self.assertRaises(SystemExit) as exit_result:
                    telemetry.main()
            self.assertEqual(exit_result.exception.code, 0)
            summary = json.loads((path/'telemetry_summary.json').read_text())
            rows = report.read_rows(path/'telemetry.jsonl')
            self.assertEqual(summary['schema_version'], 2)
            self.assertEqual(summary['samples'], len(rows))
            self.assertGreater(len(rows), 0)
            self.assertTrue(all(row['pid'] == summary['pid'] for row in rows))
            self.assertTrue(all(row['telemetry_run_id'] == summary['telemetry_run_id'] for row in rows))
            self.assertLess(summary['command_started_unix_seconds'], summary['command_exit_observed_unix_seconds'])
            self.assertGreater(summary['command_observed_wall_seconds'], 0)
            cpu = report.child_cpu_statistics(summary)
            if telemetry.resource is not None:
                self.assertGreater(cpu['child_cpu_total_seconds'], 0)
                self.assertAlmostEqual(cpu['child_cpu_core_equivalent'], cpu['child_cpu_total_seconds'] / summary['command_observed_wall_seconds'])
            self.assertFalse((path/'telemetry_summary.json.tmp').exists())
        self.assertEqual(lifecycle, ['init', 'shutdown'])

    def test_progress_and_shutdown_have_independent_deadlines(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory)
            monitor = telemetry.Progress(path, 10., 5., 3.)
            self.assertIsNone(monitor.expired(14.))
            (path / 'scenes.jsonl').write_text('{}\n')
            self.assertIsNone(monitor.expired(15.))
            self.assertIsNone(monitor.expired(19.))
            self.assertEqual(monitor.expired(20.), 'capture')
            (path / 'summary.json.pending').write_text('{}')
            self.assertIsNone(monitor.expired(21.))
            (path / 'summary.json.pending').rename(path / 'summary.json')
            self.assertIsNone(monitor.expired(23.))
            self.assertEqual(monitor.expired(24.), 'shutdown')

    def test_shutdown_timeout_stops_child_and_preserves_failure_evidence(self):
        lifecycle = []
        nvml = self.command_nvml(lifecycle)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory)
            argv = ['indoor_telemetry.py', '--output', directory, '--interval', '.005',
                    '--baseline-seconds', '0', '--shutdown-timeout', '.03', '--',
                    sys.executable, '-c',
                    'import pathlib, sys, time; pathlib.Path(sys.argv[1]).touch(); time.sleep(5)',
                    str(path / 'summary.json.pending')]
            with patch.dict(sys.modules, {'pynvml': nvml}), patch.object(sys, 'argv', argv):
                with self.assertRaises(SystemExit) as result:
                    telemetry.main()
            self.assertEqual(result.exception.code, 124)
            summary = json.loads((path / 'telemetry_summary.json').read_text())
            self.assertEqual(summary['timeout_phase'], 'shutdown')
            self.assertGreater(summary['samples'], 0)
            # A cooperative process may exit zero on termination.
            summary['exit_code'] = 0
            (path / 'telemetry_summary.json').write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, 'timed out during shutdown'):
                report.summarize_telemetry(path, {}, [])
        self.assertEqual(lifecycle, ['init', 'shutdown'])

    def test_bounds_and_output_reuse(self):
        for interval, baseline in [(0, 1), (-1, 0), (float('nan'), 0), (float('inf'), 0), (.5, -1), (.5, float('nan'))]:
            with self.assertRaises(ValueError):
                telemetry.validate_options(interval, baseline)
        telemetry.validate_options(.5, 0)
        for limit in (0., -1., float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                telemetry.validate_options(.5, 0, progress_timeout=limit)
            with self.assertRaises(ValueError):
                telemetry.validate_options(.5, 0, shutdown_timeout=limit)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory)
            telemetry.prepare_output(path)
            for artifact in telemetry.ARTIFACTS:
                (path/artifact).touch()
                with self.assertRaises(ValueError):
                    telemetry.prepare_output(path)
                (path/artifact).unlink()


if __name__ == '__main__':
    unittest.main()
