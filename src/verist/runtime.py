"""Isolated local embedding processes and spoiler-free GPU admission checks."""

import ctypes
from contextlib import contextmanager
from ctypes import wintypes
import json
import os
import socket
import subprocess
import time
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np

from .security import ensure_within_root


@contextmanager
def gpu_process_lock(workspace_dir, *, deadline=None):
    """Cross-process model lifetime lock; persistent file, automatically released.

    Waiting never kills an owner, changes Ollama, or silently changes models.
    A process crash releases its OS byte lock. All GPU entry points use this lock
    before measuring free VRAM, so admission cannot race another local worker.
    """
    root = ensure_within_root(workspace_dir, ".locks")
    root.mkdir(parents=True, exist_ok=True)
    path = ensure_within_root(workspace_dir, root / "gpu.lock")
    with path.open("a+b") as stream:
        if stream.seek(0, os.SEEK_END) == 0:
            stream.write(b"0")
            stream.flush()
        if os.name == "nt":
            import msvcrt
            while True:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("ERR_GPU_LOCK_TIMEOUT")
                stream.seek(0)
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (13, 11, 36):
                        raise
                    time.sleep(0.05)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            while True:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("ERR_GPU_LOCK_TIMEOUT")
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    time.sleep(0.05)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)


class PausedError(RuntimeError):
    def __init__(self, code, state):
        super().__init__(code)
        self.code = code
        self.state = state


def query_free_vram_mb(nvidia_smi_runner=None) -> int | None:
    runner = nvidia_smi_runner or subprocess.run
    try:
        result = runner(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        value = int(result.stdout.splitlines()[0].strip())
        return value if value >= 0 else None
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def check_vram_or_pause(store, run_id, estimated_vram_mb, *, free_vram_mb=None) -> dict:
    free_mb = query_free_vram_mb() if free_vram_mb is None else free_vram_mb
    safety_buffer_mb = store.get_config(run_id)["vram"]["safety_buffer_mb"]
    required = estimated_vram_mb + safety_buffer_mb
    if free_mb is None or free_mb < required:
        state = store.pause(run_id, "PAUSED_INSUFFICIENT_VRAM", {
            "free_vram_mb": max(0, free_mb or 0),
            "estimated_vram_mb": int(estimated_vram_mb),
            "safety_buffer_mb": int(safety_buffer_mb),
        })
        raise PausedError("PAUSED_INSUFFICIENT_VRAM", state)
    return {"free_vram_mb": free_mb, "required_vram_mb": required}


class _WindowsJobObject:
    """Kill the entire child tree on handle close, including parent crashes."""

    def __init__(self):
        self.handle = None
        if os.name != "nt":
            return

        class BasicLimits(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong), ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD), ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD),
            ]

        class IOCounters(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BasicLimits), ("IoInfo", IOCounters),
                        ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        self._kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self._kernel.CreateJobObjectW.restype = wintypes.HANDLE
        self._kernel.SetInformationJobObject.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        self._kernel.SetInformationJobObject.restype = wintypes.BOOL
        self._kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self._kernel.AssignProcessToJobObject.restype = wintypes.BOOL
        self._kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self._kernel.CloseHandle.restype = wintypes.BOOL
        self.handle = self._kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ValueError("ERR_WINDOWS_JOB_OBJECT")
        limits = ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
        if not self._kernel.SetInformationJobObject(
                self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            self.close()
            raise ValueError("ERR_WINDOWS_JOB_OBJECT")

    def assign(self, process):
        if self.handle is not None:
            if not self._kernel.AssignProcessToJobObject(self.handle, int(process._handle)):
                raise ValueError("ERR_WINDOWS_JOB_OBJECT")

    def close(self):
        if self.handle is not None:
            self._kernel.CloseHandle(self.handle)
            self.handle = None


class Embedder(Protocol):
    @property
    def model_id(self) -> str: ...

    def embed(self, texts: list[str]) -> np.ndarray: ...


class LlamaServerEmbedder:
    def __init__(self, exe_path, model_path, *, ctx_size=2048, batch_size=32,
                 startup_timeout_sec=90):
        if ctx_size < 8 or batch_size < 1 or startup_timeout_sec <= 0:
            raise ValueError("ERR_EMBEDDING_CONFIG")
        self.exe_path = str(exe_path)
        self.model_path = str(model_path)
        self.ctx_size = ctx_size
        self.batch_size = batch_size
        self.startup_timeout_sec = startup_timeout_sec
        self.port = None
        self._process = None
        self._job = None
        # Local book text must never pass through an environment-configured proxy.
        self._http = build_opener(ProxyHandler({}))

    @property
    def model_id(self) -> str:
        return self.model_path

    def __enter__(self):
        if self._process is not None:
            raise ValueError("ERR_LLAMA_SERVER_START")
        try:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                self.port = listener.getsockname()[1]
            self._job = _WindowsJobObject()
            flags = 0
            if os.name == "nt":
                # Assign before any model code runs or descendants can spawn.
                flags = subprocess.CREATE_NO_WINDOW | 0x00000004  # CREATE_SUSPENDED
            self._process = subprocess.Popen([
                self.exe_path, "--model", self.model_path, "--embeddings", "--pooling", "cls",
                "--host", "127.0.0.1", "--port", str(self.port),
                "--ctx-size", str(self.ctx_size), "--ubatch-size", str(self.ctx_size),
                "--batch-size", str(self.ctx_size), "-ngl", "99",
            ], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, creationflags=flags)
            self._job.assign(self._process)
            if os.name == "nt":
                # Popen closes the primary thread handle; resume the suspended process.
                resume = ctypes.WinDLL("ntdll").NtResumeProcess
                resume.argtypes = [wintypes.HANDLE]
                resume.restype = wintypes.LONG
                if resume(int(self._process._handle)) < 0:
                    raise ValueError("ERR_LLAMA_SERVER_START")
            deadline = time.monotonic() + self.startup_timeout_sec
            while time.monotonic() < deadline:
                if self._process.poll() is not None:
                    break
                try:
                    with self._http.open(
                            f"http://127.0.0.1:{self.port}/health",
                            timeout=min(1, max(0.01, deadline - time.monotonic()))) as response:
                        if response.status == 200:
                            return self
                except (OSError, URLError):
                    pass
                time.sleep(min(0.1, max(0, deadline - time.monotonic())))
        except BaseException as exc:
            try:
                self.__exit__(None, None, None)
            except OSError:
                pass
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise ValueError("ERR_LLAMA_SERVER_START") from None
        self.__exit__(None, None, None)
        raise ValueError("ERR_LLAMA_SERVER_START")

    def __exit__(self, *args):
        try:
            if self._job is not None:
                self._job.close()
            if self._process is not None:
                if self._process.poll() is None:
                    try:
                        self._process.terminate()
                    except ProcessLookupError:
                        pass
                try:
                    self._process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._process.kill()
                    self._process.wait()
        finally:
            self._process = None
            self._job = None

    def _request_embeddings(self, texts):
        request = Request(f"http://127.0.0.1:{self.port}/v1/embeddings",
                          data=json.dumps({"input": texts}).encode("utf-8"),
                          headers={"Content-Type": "application/json"}, method="POST")
        with self._http.open(request, timeout=60) as response:
            payload = json.load(response)
        data = sorted(payload["data"], key=lambda item: item["index"])
        if [item["index"] for item in data] != list(range(len(texts))):
            raise ValueError("ERR_EMBEDDINGS")
        vectors = np.asarray([item["embedding"] for item in data], dtype=np.float32)
        if (vectors.ndim != 2 or vectors.shape[1] == 0
                or not np.isfinite(vectors).all()):
            raise ValueError("ERR_EMBEDDINGS")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms == 0).any():
            raise ValueError("ERR_EMBEDDINGS")
        return vectors / norms

    def _embed_batch(self, texts):
        try:
            return self._request_embeddings(texts)
        except HTTPError as exc:
            # Error bodies can echo input. Inspect locally, never propagate them.
            detail = exc.read(8192).lower()
            if exc.code not in (400, 413) or not any(
                    word in detail for word in (b"token", b"context", b"too long", b"too large")):
                raise ValueError("ERR_EMBEDDINGS") from None
        if len(texts) > 1:
            return np.concatenate([self._embed_batch([text]) for text in texts], axis=0)
        if len(texts[0]) <= 1:
            raise ValueError("ERR_EMBEDDINGS")
        return self._embed_batch([texts[0][:len(texts[0]) // 2]])

    def embed(self, texts: list[str]) -> np.ndarray:
        if self._process is None or self._process.poll() is not None:
            raise ValueError("ERR_LLAMA_SERVER_NOT_RUNNING")
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        try:
            # UTF-8 decode drops only an incomplete final code point.
            char_limit = min(1500, self.ctx_size // 2)
            byte_limit = min(6000, self.ctx_size * 2)
            bounded = [text[:char_limit].encode("utf-8")[:byte_limit].decode("utf-8", "ignore")
                       for text in texts]
            batches = [self._embed_batch(bounded[start:start + self.batch_size])
                       for start in range(0, len(bounded), self.batch_size)]
            return np.concatenate(batches, axis=0)
        except (OSError, URLError, ValueError, KeyError, TypeError, OverflowError):
            raise ValueError("ERR_EMBEDDINGS") from None
