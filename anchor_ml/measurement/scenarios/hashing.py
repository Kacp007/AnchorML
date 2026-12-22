"""
Scenario XIV part 1, artifact hashing from disk: how long the app's artifact
hash takes, from 1 MiB to several GiB.

The measured call is the app's own ``sha256_path`` (``sha256_file`` for a
file, the canonical ``sha256_directory`` for a model folder), reading 4 KiB
at a time. Subjects:

* synthetic files of random bytes in ``hash-corpus/`` (sizes in MiB from
  ``--k``, default 1, 10, 100, 1024, 4096, 8192), written once and kept;
* real artifacts given with ``--artifact`` (a model file or folder).

Every subject has three cells (``param``), ``k`` being its size in bytes:

* ``cold``: the subject's files are evicted from the page cache before the
  visit (``measurement/page_cache.py``), so the hash reads from disk;
* ``warm``: the files are read once before the visit, so the hash reads
  from RAM and measures SHA-256 plus Python's per-chunk overhead;
* ``warm-1mib``: as ``warm``, but with 1 MiB chunks. Not the app's setting:
  it shows how much of ``warm`` is the 4 KiB chunking.

Preparing a visit (eviction or pre-read) is outside the timed code. The
digest of every visit must equal the subject's first one; any difference
aborts the run. The scenario never talks to the chain.
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from anchor_ml.core.hashing import artifact_files, sha256_path
from anchor_ml.measurement import page_cache
from anchor_ml.measurement.probe import TxProbe
from anchor_ml.measurement.registry import ScenarioOptions, register
from anchor_ml.measurement.runner import CELL_COLUMNS, Cell, Metric, RepetitionResult, Scenario

DEFAULT_SIZES_MIB = (1, 10, 100, 1024, 4096, 8192)
CORPUS_DIR = "hash-corpus"
COLD, WARM, WARM_1MIB = "cold", "warm", "warm-1mib"
MODES = (COLD, WARM, WARM_1MIB)
APP_CHUNK = 4096
LARGE_CHUNK = 1 << 20
MIB = 1 << 20
# Synthetic files are written in blocks of this size.
_WRITE_BLOCK = 64 * MIB
# Eviction is checked on the largest synthetic file up to this size.
_CALIBRATION_MAX = 1024 * MIB

UNIT_COLUMNS = ["kind", "files", "bytes", "chunk", "hash_ms", "throughput_mib_s",
                "prepare_ms", "digest"]
HOST_COLUMNS = ["host_cpu", "host_cores", "host_ram_gb", "host_platform", "host_python",
                "corpus_disk", "purge_method", "purge_calibration"]


@dataclass(frozen=True)
class Subject:
    name: str
    path: Path
    kind: str  # "synthetic", "file" or "folder"
    files: Tuple[Path, ...]
    size: int


def synthetic_name(size_mib: int) -> str:
    return f"random_{size_mib}MiB.bin"


def write_random_file(path: Path, size: int) -> None:
    """*size* random bytes at *path*, written through a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    left = size
    with open(tmp, "wb") as f:
        while left:
            block = min(left, _WRITE_BLOCK)
            f.write(os.urandom(block))
            left -= block
    tmp.replace(path)


def _subject(path: Path, name: Optional[str] = None, kind: Optional[str] = None) -> Subject:
    if path.is_dir():
        files = tuple(artifact_files(path, canonical_artifact=True))
        if not files:
            raise ValueError(f"{path} holds no artifact files")
        return Subject(name or path.name, path, kind or "folder", files,
                       sum(f.stat().st_size for f in files))
    if not path.is_file():
        raise FileNotFoundError(f"Artifact not found: {path}")
    return Subject(name or path.name, path, kind or "file", (path,), path.stat().st_size)


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 6)


def _disk_of(path: Path) -> str:
    """Best effort: the model of the physical disk holding *path* (Windows)."""
    if sys.platform != "win32":
        return ""
    letter = path.resolve().drive.rstrip(":")
    script = (f"$p = Get-Partition -DriveLetter {letter}; $d = Get-PhysicalDisk | "
              "Where-Object DeviceId -eq $p.DiskNumber; "
              "\"$($d.FriendlyName) ($($d.MediaType), $($d.BusType))\"")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip()
    except Exception:
        return ""


class HashingScenario(Scenario):
    key = "hashing"
    default_repetitions = 10
    uses_chain = False
    # One unmeasured warm hash of the smallest subject.
    warmup_runs = 1
    metrics = (
        Metric("hash_ms", "ms", digits=3),
        Metric("throughput_mib_s", "MiB/s", digits=1),
    )
    raw_columns = CELL_COLUMNS + ["warmup"] + UNIT_COLUMNS
    environment_columns = HOST_COLUMNS

    def __init__(self, root: Path, *, sizes_mib: Optional[Sequence[int]] = None,
                 artifacts: Sequence[Path] = (), purge: str = "file",
                 run_id: Optional[str] = None,
                 log_disk: Callable[[Path], str] = _disk_of):
        super().__init__(run_id)
        if purge not in page_cache.METHODS:
            raise ValueError(f"--purge must be one of {', '.join(page_cache.METHODS)}")
        self.root = Path(root)
        self.corpus = self.root / CORPUS_DIR
        self.sizes_mib = sorted({int(s) for s in (sizes_mib or DEFAULT_SIZES_MIB)})
        if self.sizes_mib and self.sizes_mib[0] < 1:
            raise ValueError("Synthetic sizes are whole MiB, at least 1")
        self.purge = purge
        self._disk_of = log_disk
        # Real artifacts are resolved now (a typo fails before the corpus is written).
        self.artifacts: List[Subject] = []
        for path in artifacts:
            resolved = path if path.is_absolute() else self.root / path
            self.artifacts.append(_subject(resolved))
        self.subjects: List[Subject] = []
        self.digests: Dict[str, str] = {}
        self.calibration: Optional[page_cache.Calibration] = None

    # -- cells ---------------------------------------------------------

    def _planned(self) -> List[Tuple[str, int]]:
        """(name, size) of every subject, before the corpus exists."""
        planned = [(synthetic_name(s), s * MIB) for s in self.sizes_mib]
        planned += [(a.name, a.size) for a in self.artifacts]
        names = [name for name, _ in planned]
        if len(set(names)) != len(names):
            raise ValueError(f"Subject names must be unique: {names}")
        return planned

    def cells(self) -> List[Cell]:
        return [Cell(mode, size, name) for name, size in self._planned() for mode in MODES]

    # -- setup ---------------------------------------------------------

    def setup(self, probe: Optional[TxProbe], log: Callable[[str], None]) -> None:
        synthetic = []
        for size_mib in self.sizes_mib:
            path = self.corpus / synthetic_name(size_mib)
            if not path.is_file() or path.stat().st_size != size_mib * MIB:
                log(f"Writing {path.name} ({size_mib} MiB of random bytes)...")
                write_random_file(path, size_mib * MIB)
            synthetic.append(_subject(path, kind="synthetic"))
        self.subjects = synthetic + self.artifacts
        target = self._calibration_target()
        log(f"Checking that '{self.purge}' eviction gives cold reads ({target.name})...")
        self.calibration = page_cache.calibrate(target, self.purge)
        log(f"  {self.calibration.describe()}")

    def _calibration_target(self) -> Path:
        files = [f for s in self.subjects for f in s.files]
        fitting = [f for f in files if f.stat().st_size <= _CALIBRATION_MAX]
        return max(fitting or files, key=lambda f: f.stat().st_size)

    def environment(self) -> Dict[str, Any]:
        from anchor_ml.provenance.schema import capture_environment

        env = capture_environment()
        return {
            "host_cpu": env.cpu, "host_cores": env.cpu_cores, "host_ram_gb": env.ram_gb,
            "host_platform": env.platform, "host_python": env.python,
            "corpus_disk": self._disk_of(self.corpus), "purge_method": self.purge,
            "purge_calibration": self.calibration.describe() if self.calibration else "",
        }

    # -- one visit -----------------------------------------------------

    def _by_name(self, name: str) -> Subject:
        for subject in self.subjects:
            if subject.name == name:
                return subject
        raise KeyError(name)

    def measure(self, subject: Subject, mode: str) -> Dict[str, Any]:
        """Prepare the cache for *mode*, then time one hash of *subject*."""
        started = time.perf_counter()
        if mode == COLD:
            page_cache.evict(subject.files, self.purge)
        else:
            page_cache.read_through(subject.files)
        prepared = time.perf_counter()
        chunk = LARGE_CHUNK if mode == WARM_1MIB else APP_CHUNK
        t0 = time.perf_counter()
        digest = sha256_path(subject.path, chunk=chunk)
        seconds = time.perf_counter() - t0
        known = self.digests.setdefault(subject.name, digest)
        if digest != known:
            raise RuntimeError(f"{subject.name}: digest changed between visits "
                               f"({known[:16]}… then {digest[:16]}…); the file was modified")
        return {
            "kind": subject.kind, "files": len(subject.files), "bytes": subject.size,
            "chunk": chunk, "hash_ms": _ms(seconds),
            "throughput_mib_s": round(subject.size / MIB / seconds, 1) if seconds > 0 else "",
            "prepare_ms": _ms(prepared - started), "digest": digest,
        }

    def warmup(self, probe: Optional[TxProbe],
               log: Callable[[str], None]) -> List[Tuple[Optional[Cell], Any]]:
        smallest = min(self.subjects, key=lambda s: s.size)
        cell = Cell(WARM, smallest.size, smallest.name)
        return [(cell, self.measure(smallest, WARM)) for _ in range(self.warmup_runs)]

    def run_repetition(self, probe: Optional[TxProbe], cell: Cell, repetition: int,
                       rng: random.Random) -> RepetitionResult:
        row = self.measure(self._by_name(cell.subject), cell.param)
        return RepetitionResult(
            units=[row],
            log=f"{row['hash_ms']:.1f} ms, {row['throughput_mib_s']} MiB/s")


@register("hashing", "XIV part 1: SHA-256 of artifacts from disk, cold and warm, 1 MiB to GiB")
def build(bc, options: ScenarioOptions) -> HashingScenario:
    return HashingScenario(bc.ctx.root, sizes_mib=options.ks, artifacts=options.artifacts,
                           purge=options.purge, run_id=options.run_id)
