"""
Dropping files from the operating system's page cache, for cold reads.

A file read twice comes the second time from RAM. A cold measurement must
first make the system forget the file's pages:

* ``file`` (default): per file, without privileges.
  - Windows: open the file with ``FILE_FLAG_NO_BUFFERING`` and close it.
    NTFS flushes and purges a file's cached data when a non-cached handle is
    opened and nothing maps the file.
  - Linux: ``posix_fadvise(POSIX_FADV_DONTNEED)``.
* ``standby`` (Windows only): purge the whole standby list, as RAMMap's
  "Empty Standby List" does. It needs an elevated shell and affects every
  process.

Neither is guaranteed by the platform, so :func:`calibrate` checks that a
read after eviction is clearly slower than a cached read before the
measurement relies on it.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Union

METHODS = ("file", "standby")
_READ_BLOCK = 1 << 20


class EvictionUnavailable(RuntimeError):
    """The chosen method does not work here (platform or privileges)."""


# ----------------------------------------------------------------------
# Windows
# ----------------------------------------------------------------------

def _win_evict_file(path: Path) -> None:
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel32.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    generic_read = 0x80000000
    share_all = 0x1 | 0x2 | 0x4
    open_existing = 3
    no_buffering = 0x20000000
    handle = create(str(path), generic_read, share_all, None, open_existing, no_buffering, None)
    if handle in (None, wintypes.HANDLE(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    kernel32.CloseHandle(handle)


def _win_purge_standby_list() -> None:
    import ctypes
    from ctypes import wintypes

    ntdll = ctypes.WinDLL("ntdll")
    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class LUID(ctypes.Structure):
        _fields_ = [("LowPart", wintypes.DWORD), ("HighPart", wintypes.LONG)]

    class TOKEN_PRIVILEGES(ctypes.Structure):
        _fields_ = [("PrivilegeCount", wintypes.DWORD), ("Luid", LUID),
                    ("Attributes", wintypes.DWORD)]

    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    advapi32.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD,
                                          ctypes.POINTER(wintypes.HANDLE)]
    advapi32.LookupPrivilegeValueW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR,
                                               ctypes.POINTER(LUID)]
    advapi32.AdjustTokenPrivileges.argtypes = [wintypes.HANDLE, wintypes.BOOL,
                                               ctypes.POINTER(TOKEN_PRIVILEGES), wintypes.DWORD,
                                               wintypes.LPVOID, wintypes.LPVOID]
    ntdll.NtSetSystemInformation.argtypes = [ctypes.c_int, wintypes.LPVOID, wintypes.ULONG]
    ntdll.NtSetSystemInformation.restype = ctypes.c_long
    token = wintypes.HANDLE()
    adjust_privileges, query = 0x20, 0x8
    if not advapi32.OpenProcessToken(kernel32.GetCurrentProcess(), adjust_privileges | query,
                                     ctypes.byref(token)):
        raise ctypes.WinError(ctypes.get_last_error())
    luid = LUID()
    if not advapi32.LookupPrivilegeValueW(None, "SeProfileSingleProcessPrivilege",
                                          ctypes.byref(luid)):
        raise ctypes.WinError(ctypes.get_last_error())
    privileges = TOKEN_PRIVILEGES(1, luid, 0x2)  # SE_PRIVILEGE_ENABLED
    ok = advapi32.AdjustTokenPrivileges(token, False, ctypes.byref(privileges), 0, None, None)
    kernel32.CloseHandle(token)
    not_all_assigned = 1300
    if not ok or ctypes.get_last_error() == not_all_assigned:
        raise EvictionUnavailable(
            "Purging the standby list needs an elevated (administrator) shell.")
    system_memory_list_information = 80
    memory_purge_standby_list = ctypes.c_int(4)
    status = ntdll.NtSetSystemInformation(system_memory_list_information,
                                          ctypes.byref(memory_purge_standby_list),
                                          ctypes.sizeof(memory_purge_standby_list))
    if status != 0:
        raise EvictionUnavailable(f"NtSetSystemInformation refused (NTSTATUS {status & 0xFFFFFFFF:#x})")


# ----------------------------------------------------------------------
# Public
# ----------------------------------------------------------------------

def evict(paths: Iterable[Union[str, Path]], method: str = "file") -> None:
    """Make the next read of every file in *paths* come from disk."""
    if method not in METHODS:
        raise ValueError(f"Unknown eviction method {method!r}; choose from {', '.join(METHODS)}")
    paths = [Path(p) for p in paths]
    if method == "standby":
        if sys.platform != "win32":
            raise EvictionUnavailable("The standby-list purge exists on Windows only.")
        _win_purge_standby_list()
        return
    for path in paths:
        if sys.platform == "win32":
            _win_evict_file(path)
        elif hasattr(os, "posix_fadvise"):
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        else:
            raise EvictionUnavailable(f"No per-file eviction on {sys.platform}.")


def read_through(paths: Iterable[Union[str, Path]]) -> int:
    """Read every file once into one reused buffer, discarding the data
    (bytes read). Reusing the buffer keeps a cached read at memory speed;
    a fresh ``bytes`` per block would cap it near disk speed."""
    total = 0
    buffer = bytearray(_READ_BLOCK)
    for path in paths:
        with open(path, "rb", buffering=0) as f:
            while True:
                n = f.readinto(buffer)
                if not n:
                    break
                total += n
    return total


@dataclass(frozen=True)
class Calibration:
    method: str
    path: str
    bytes: int
    warm_mib_s: float
    cold_mib_s: float

    @property
    def ratio(self) -> float:
        return self.warm_mib_s / self.cold_mib_s if self.cold_mib_s else float("inf")

    def describe(self) -> str:
        return (f"{self.method}: cached read {self.warm_mib_s:.0f} MiB/s, after eviction "
                f"{self.cold_mib_s:.0f} MiB/s ({self.ratio:.1f}x) on {Path(self.path).name}")


def _mib_s(nbytes: int, seconds: float) -> float:
    return nbytes / (1 << 20) / seconds if seconds > 0 else float("inf")


def calibrate(path: Union[str, Path], method: str = "file", min_ratio: float = 1.5) -> Calibration:
    """Check that *method* evicts *path*: a read after eviction must be at
    least *min_ratio* times slower than a cached one. Raises
    :class:`EvictionUnavailable` otherwise."""
    path = Path(path)
    read_through([path])
    started = time.perf_counter()
    nbytes = read_through([path])
    warm = _mib_s(nbytes, time.perf_counter() - started)
    evict([path], method)
    started = time.perf_counter()
    read_through([path])
    cold = _mib_s(nbytes, time.perf_counter() - started)
    result = Calibration(method, str(path), nbytes, round(warm, 1), round(cold, 1))
    if result.ratio < min_ratio:
        raise EvictionUnavailable(
            f"Eviction does not seem to work ({result.describe()}); a cold read would be "
            "a cached one.")
    return result
