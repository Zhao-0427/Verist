"""Local, isolated JSON inference with fixed, spoiler-free error codes."""

import ctypes
from ctypes import wintypes
import json
import math
import os
import re
import socket
import subprocess
import time
from typing import Protocol
from urllib.request import ProxyHandler, Request, build_opener

from .runtime import _WindowsJobObject


class LLMClient(Protocol):
    @property
    def model_id(self) -> str: ...

    def complete_json(self, system_prompt: str, user_prompt: str, *,
                      json_schema: dict | None = None, max_tokens: int | None = None,
                      temperature: float | None = None) -> dict: ...


class LlamaServerLLM:
    def __init__(self, exe_path, model_path, *, ctx_size=16384, max_tokens=6144,
                 temperature=0.6, top_p=0.95, top_k=20, min_p=0.0,
                 presence_penalty=0.0, repeat_penalty=1.0,
                 startup_timeout_sec=300, request_timeout_sec=300,
                 reasoning_budget=3072, flash_attn="on", fit="on",
                 cache_type_k="q8_0", cache_type_v="q8_0"):
        try:
            cache_types = {"", "f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "iq4_nl", "q5_0", "q5_1"}
            if (not isinstance(fit, str) or fit not in {"on", "off"}
                    or any(not isinstance(v, str) or v not in cache_types
                           for v in (cache_type_k, cache_type_v))
                    or not all(type(v) in (int, float) and math.isfinite(v)
                               for v in (top_p, min_p, presence_penalty, repeat_penalty))
                    or not 0 < top_p <= 1 or not 0 <= min_p <= 1 or repeat_penalty <= 0
                    or type(top_k) is not int or top_k < 0):
                raise ValueError
            if (not exe_path or not model_path
                    or type(ctx_size) is not int or ctx_size < 8
                    or type(max_tokens) is not int or max_tokens < 1
                    or type(reasoning_budget) is not int
                    or not isinstance(flash_attn, str) or flash_attn not in {"on", "off", "auto"}
                    or not all(type(v) in (int, float) and math.isfinite(v) and v > 0
                               for v in (startup_timeout_sec, request_timeout_sec))
                    or type(temperature) not in (int, float)
                    or not math.isfinite(temperature) or temperature < 0):
                raise ValueError
            self.exe_path, self.model_path = str(exe_path), str(model_path)
            self._http = build_opener(ProxyHandler({}))
        except Exception:
            raise ValueError("ERR_LLM_CONFIG") from None
        self.ctx_size, self.max_tokens, self.temperature = ctx_size, max_tokens, temperature
        self.startup_timeout_sec, self.request_timeout_sec = startup_timeout_sec, request_timeout_sec
        self.reasoning_budget = reasoning_budget
        self.flash_attn = flash_attn
        self.fit, self.cache_type_k, self.cache_type_v = fit, cache_type_k, cache_type_v
        self.top_p, self.top_k, self.min_p = top_p, top_k, min_p
        self.presence_penalty, self.repeat_penalty = presence_penalty, repeat_penalty
        self.port = self._process = self._job = None

    @property
    def model_id(self) -> str:
        return self.model_path

    def __enter__(self):
        if self._process is not None:
            raise ValueError("ERR_LLM_START")
        try:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                self.port = listener.getsockname()[1]
            self._job = _WindowsJobObject()
            flags = subprocess.CREATE_NO_WINDOW | 0x00000004 if os.name == "nt" else 0
            args = [self.exe_path, "--model", self.model_path, "--host", "127.0.0.1",
                    "--port", str(self.port), "--ctx-size", str(self.ctx_size),
                    "--parallel", "1", "-fa", self.flash_attn]
            args += ["--fit", "on"] if self.fit == "on" else ["-ngl", "99"]
            if self.cache_type_k:
                args += ["-ctk", self.cache_type_k]
            if self.cache_type_v:
                args += ["-ctv", self.cache_type_v]
            if self.reasoning_budget >= 0:
                args += ["--reasoning-budget", str(self.reasoning_budget)]
            self._process = subprocess.Popen(
                args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, creationflags=flags)
            self._job.assign(self._process)
            if os.name == "nt":
                resume = ctypes.WinDLL("ntdll").NtResumeProcess
                resume.argtypes, resume.restype = [wintypes.HANDLE], wintypes.LONG
                if resume(int(self._process._handle)) < 0:
                    raise ValueError("ERR_LLM_START")
            deadline = time.monotonic() + self.startup_timeout_sec
            while time.monotonic() < deadline:
                if self._process.poll() is not None:
                    break
                try:
                    with self._http.open(f"http://127.0.0.1:{self.port}/health",
                                         timeout=min(1, max(0.01, deadline - time.monotonic()))) as response:
                        if response.status == 200:
                            return self
                except OSError:
                    pass
                time.sleep(min(0.1, max(0, deadline - time.monotonic())))
        except BaseException as exc:
            try:
                self.__exit__(None, None, None)
            except Exception:
                pass
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            raise ValueError("ERR_LLM_START") from None
        self.__exit__(None, None, None)
        raise ValueError("ERR_LLM_START")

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
        except Exception:
            raise ValueError("ERR_LLM_START") from None
        finally:
            self._process = self._job = None

    def complete_json(self, system_prompt: str, user_prompt: str, *, json_schema=None,
                      max_tokens=None, temperature=None) -> dict:
        if self._process is None or self._process.poll() is not None:
            raise ValueError("ERR_LLM_NOT_RUNNING")
        tokens = self.max_tokens if max_tokens is None else max_tokens
        temp = self.temperature if temperature is None else temperature
        if (type(tokens) is not int or tokens < 1 or type(temp) not in (int, float)
                or not math.isfinite(temp) or temp < 0):
            raise ValueError("ERR_LLM_CONFIG")
        try:
            response_format = ({"type": "json_schema", "json_schema": {
                "name": "verist_response", "strict": True, "schema": json_schema}}
                if json_schema is not None else {"type": "json_object"})
            request = Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                              data=json.dumps({"messages": [
                                  {"role": "system", "content": system_prompt},
                                  {"role": "user", "content": user_prompt}],
                                  "temperature": temp, "max_tokens": tokens,
                                  "response_format": response_format,
                                  "top_p": self.top_p, "top_k": self.top_k, "min_p": self.min_p,
                                  "presence_penalty": self.presence_penalty,
                                  "repeat_penalty": self.repeat_penalty}, allow_nan=False).encode("utf-8"),
                              headers={"Content-Type": "application/json"}, method="POST")
            with self._http.open(request, timeout=self.request_timeout_sec) as response:
                data = response.read()
        except Exception:
            raise ValueError("ERR_LLM_REQUEST") from None
        try:
            content = json.loads(data)["choices"][0]["message"]["content"]
            if not isinstance(content, str):
                raise ValueError
            content = content.strip()
            fenced = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", content, re.S | re.I)
            result = json.loads(fenced[1] if fenced else content)
            if not isinstance(result, dict):
                raise ValueError
            return result
        except Exception:
            raise ValueError("ERR_LLM_RESPONSE") from None
