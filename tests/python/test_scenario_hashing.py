import sys
import unittest
from pathlib import Path
from unittest import mock

from anchor_ml.chain import BlockchainService
from anchor_ml.core.csvio import read_csv
from anchor_ml.core.hashing import sha256_directory, sha256_file, sha256_path
from anchor_ml.measurement import page_cache
from anchor_ml.measurement.registry import ScenarioOptions, load
from anchor_ml.measurement.runner import Runner
from anchor_ml.measurement.scenarios.hashing import (
    COLD,
    MIB,
    WARM,
    WARM_1MIB,
    HashingScenario,
    synthetic_name,
)
from fake_chain import FakeProject, FakeProvider, fake_web3

CALIBRATED = page_cache.Calibration("file", "x.bin", MIB, 9000.0, 1500.0)


class HashingTestCase(unittest.TestCase):
    def setUp(self):
        self.project = FakeProject()
        self.addCleanup(self.project.close)
        self.project.deploy("bench", 31337)
        self.ctx = self.project.context("bench")
        self.provider = FakeProvider(chain_id=31337)
        self.bc = BlockchainService(context=self.ctx, web3=fake_web3(self.provider),
                                    sleep=lambda s: None)
        self.root = self.project.root
        folder = self.root / "models" / "clf_v1.0.0"
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}", encoding="utf-8")
        (folder / "model.safetensors").write_bytes(b"w" * 3000)
        (folder / "README.md").write_text("model card", encoding="utf-8")
        self.folder = folder
        patcher = mock.patch.object(page_cache, "calibrate", return_value=CALIBRATED)
        patcher.start()
        self.addCleanup(patcher.stop)

    def scenario(self, **kw):
        kw.setdefault("sizes_mib", [1, 2])
        kw.setdefault("artifacts", [Path("models/clf_v1.0.0")])
        return HashingScenario(self.root, log_disk=lambda path: "test disk", **kw)

    def run_scenario(self, scenario=None, repetitions=2, seed=3):
        scenario = scenario or self.scenario()
        runner = Runner(self.bc, scenario, repetitions=repetitions, seed=seed,
                        results=self.ctx.results, log=lambda line: None)
        return scenario, runner.run()


class HashingScenarioTests(HashingTestCase):
    def test_three_cells_per_subject_sized_in_bytes(self):
        cells = self.scenario().cells()
        self.assertEqual(len(cells), 3 * 3)
        sizes = {c.subject: c.k for c in cells}
        self.assertEqual(sizes[synthetic_name(1)], MIB)
        self.assertEqual(sizes[synthetic_name(2)], 2 * MIB)
        # The model card is not part of the canonical artifact.
        self.assertEqual(sizes["clf_v1.0.0"], 2 + 3000)
        self.assertEqual({c.param for c in cells}, {COLD, WARM, WARM_1MIB})

    def test_a_run_hashes_every_cell_with_the_apps_function(self):
        _, result = self.run_scenario()
        self.assertIsNone(result.aborted, result.aborted)
        raw = read_csv(result.raw_path)
        measured = [r for r in raw if r["warmup"] == "False"]
        self.assertEqual(len(measured), 2 * 9)
        self.assertEqual(len(raw) - len(measured), 1)
        expected = {
            synthetic_name(1): sha256_file(self.root / "hash-corpus" / synthetic_name(1)),
            "clf_v1.0.0": sha256_directory(self.folder, canonical_artifact=True),
        }
        for row in measured:
            if row["subject"] in expected:
                self.assertEqual(row["digest"], expected[row["subject"]])
            self.assertEqual(row["chunk"], str(MIB if row["param"] == WARM_1MIB else 4096))

    def test_the_run_never_talks_to_the_chain(self):
        self.run_scenario()
        self.assertEqual(self.provider.methods(), [])

    def test_the_run_file_carries_the_host_and_the_eviction_check(self):
        _, result = self.run_scenario()
        rows = read_csv(result.summary_path)
        self.assertEqual(len(rows), 9 * 2)
        self.assertEqual({r["metric"] for r in rows}, {"hash_ms", "throughput_mib_s"})
        self.assertEqual({r["n"] for r in rows}, {"2"})
        self.assertNotIn("corpus_disk", rows[0])
        [run] = read_csv(result.run_path)
        self.assertEqual(run["corpus_disk"], "test disk")
        self.assertEqual(run["purge_calibration"], CALIBRATED.describe())
        self.assertEqual(run["network_nodes_source"], "local measurement, no chain access")
        self.assertEqual(result.runs_path.name, "bench_hashing_runs.csv")
        self.assertTrue(result.raw_path.name.startswith("bench_hashing_"))
        self.assertEqual(result.cumulative_path.name, "bench_hashing.csv")

    def test_cold_visits_evict_and_warm_visits_pre_read(self):
        scenario = self.scenario(sizes_mib=[1], artifacts=[])
        with mock.patch.object(page_cache, "evict") as evict, \
                mock.patch.object(page_cache, "read_through") as read:
            self.run_scenario(scenario, repetitions=1)
        corpus_file = self.root / "hash-corpus" / synthetic_name(1)
        evict.assert_called_once_with((corpus_file,), "file")
        # Warm-up, warm and warm-1mib each read the file first.
        self.assertEqual(read.call_count, 3)

    def test_the_console_report_shows_the_scenarios_own_metrics(self):
        from anchor_ml.measurement.console import execute

        scenario = self.scenario(sizes_mib=[1], artifacts=[])
        runner = Runner(self.bc, scenario, repetitions=1, seed=3,
                        results=self.ctx.results, log=lambda line: None)
        lines = []
        self.assertEqual(execute(runner, dry_run=False, assume_yes=True, out=lines.append), 0)
        report = "\n".join(lines)
        self.assertIn("hash_ms", report)
        self.assertIn("throughput_mib_s", report)

    def test_the_corpus_is_written_once(self):
        scenario = self.scenario(sizes_mib=[1], artifacts=[])
        scenario.setup(None, lambda line: None)
        path = self.root / "hash-corpus" / synthetic_name(1)
        first = path.stat().st_mtime_ns
        self.assertEqual(path.stat().st_size, MIB)
        scenario.setup(None, lambda line: None)
        self.assertEqual(path.stat().st_mtime_ns, first)

    def test_a_changed_file_aborts_the_run(self):
        scenario = self.scenario(sizes_mib=[1], artifacts=[])
        scenario.setup(None, lambda line: None)
        subject = scenario.subjects[0]
        scenario.measure(subject, WARM)
        subject.path.write_bytes(b"x" * MIB)
        with self.assertRaises(RuntimeError):
            scenario.measure(subject, WARM)

    def test_a_missing_artifact_fails_before_anything_is_written(self):
        with self.assertRaises(FileNotFoundError):
            self.scenario(artifacts=[Path("models/nope")])
        self.assertFalse((self.root / "hash-corpus").exists())

    def test_the_registry_builds_it_from_the_cli_options(self):
        entry = load()["hashing"]
        scenario = entry.build(self.bc, ScenarioOptions(ks=[3], artifacts=[], purge="standby"))
        self.assertEqual(scenario.sizes_mib, [3])
        self.assertEqual(scenario.purge, "standby")
        self.assertFalse(scenario.uses_chain)


class ChunkTests(unittest.TestCase):
    def test_the_digest_does_not_depend_on_the_chunk(self):
        project = FakeProject()
        self.addCleanup(project.close)
        path = project.root / "f.bin"
        path.write_bytes(bytes(range(256)) * 5000)
        self.assertEqual(sha256_file(path, chunk=MIB), sha256_file(path))
        self.assertEqual(sha256_path(project.root, chunk=7), sha256_path(project.root))


class PageCacheTests(unittest.TestCase):
    def test_calibration_refuses_an_eviction_that_changes_nothing(self):
        project = FakeProject()
        self.addCleanup(project.close)
        path = project.root / "f.bin"
        path.write_bytes(b"x" * MIB)
        # Warm read takes 0.1 s, the "cold" one too: no eviction happened.
        clock = iter([0.0, 0.1, 1.0, 1.1])
        with mock.patch.object(page_cache, "evict"), \
                mock.patch.object(page_cache.time, "perf_counter", lambda: next(clock)):
            with self.assertRaises(page_cache.EvictionUnavailable):
                page_cache.calibrate(path)

    def test_calibration_passes_a_slower_cold_read(self):
        project = FakeProject()
        self.addCleanup(project.close)
        path = project.root / "f.bin"
        path.write_bytes(b"x" * MIB)
        clock = iter([0.0, 0.1, 1.0, 1.5])
        with mock.patch.object(page_cache, "evict"), \
                mock.patch.object(page_cache.time, "perf_counter", lambda: next(clock)):
            result = page_cache.calibrate(path)
        self.assertAlmostEqual(result.ratio, 5.0)

    def test_an_unknown_method_is_refused(self):
        with self.assertRaises(ValueError):
            page_cache.evict([], "magic")

    @unittest.skipUnless(sys.platform == "win32", "Windows eviction")
    def test_windows_eviction_opens_and_closes_the_file(self):
        project = FakeProject()
        self.addCleanup(project.close)
        path = project.root / "f.bin"
        path.write_bytes(b"x" * 4096)
        page_cache.evict([path])
        path.unlink()  # no handle left open


if __name__ == "__main__":
    unittest.main()
