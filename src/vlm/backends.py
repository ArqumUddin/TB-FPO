"""The ways a question reaches a model that looks: a local model served by Ollama, and Claude through its own CLI.

Each is a `send(text, images)` for the VLM judge. It returns the reply with all that is known about the call, and
`facts()` says once, before the first question, which program and which model it is."""

import base64
import io
import json
import os
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request

from PIL import Image

from src.vlm.vlm import Reply


class Unavailable(RuntimeError):
    """The program or the server that answers is not there."""


class NotIsolated(RuntimeError):
    """A Claude session had more than the question to work with: tools, MCP servers, skills, commands or plugins."""


def png(image):
    """An image as PNG, in base64."""
    kept = io.BytesIO()
    Image.fromarray(image).save(kept, format="PNG")
    return base64.b64encode(kept.getvalue()).decode()


class Ollama:
    """A model served by Ollama on this machine, through its own chat API. Every request carries the same fixed
    options. This code never starts or stops the server."""

    def __init__(self, settings, system):
        self.url, self.model, self.system = settings["url"].rstrip("/"), settings["model"], system
        self.think, self.options, self.timeout = settings["think"], settings["options"], settings["timeout"]

    def _call(self, path, body=None):
        request = urllib.request.Request(self.url + path, None if body is None else json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as answer:
                return json.loads(answer.read())
        except urllib.error.URLError as error:
            if isinstance(error, urllib.error.HTTPError):
                raise RuntimeError(f"Ollama refused {path}: {error.code} {error.read().decode(errors='replace')}")
            raise Unavailable(f"Ollama does not answer at {self.url} ({error.reason}). Start it with `ollama serve` "
                              "in the tb-fpo environment, then ask again. This code never starts or stops it."
                              ) from None

    def facts(self):
        """The server's version and the exact weights behind the model's name."""
        version = self._call("/api/version")["version"]
        for model in self._call("/api/tags")["models"]:
            if self.model in (model["name"], model["model"]):
                return {"backend": "ollama", "url": self.url, "version": version, "model": self.model,
                        "digest": model["digest"], "details": model.get("details", {}), "think": self.think,
                        "options": self.options}
        raise Unavailable(f"Ollama at {self.url} has no model {self.model}. Fetch it with `ollama pull {self.model}`")

    def _gpu_memory(self):
        """The GPU memory that the loaded model holds, in MiB, or None if Ollama does not list it."""
        loaded = [m for m in self._call("/api/ps")["models"] if self.model in (m["name"], m["model"])]
        return loaded[0]["size_vram"] / 2**20 if loaded else None

    def __call__(self, text, images):
        facts = self.facts()
        answer = self._call("/api/chat", {
            "model": self.model, "stream": False, "think": self.think, "options": self.options,
            "messages": [{"role": "system", "content": self.system},
                         {"role": "user", "content": text, "images": [png(image) for image in images]}]})
        message = answer["message"]
        return Reply(message["content"], {
            **facts, "answered_by": [answer["model"]], "thinking": message.get("thinking"),
            "input_tokens": answer.get("prompt_eval_count"), "output_tokens": answer.get("eval_count"),
            "server_seconds": answer.get("total_duration", 0) / 1e9,
            "load_seconds": answer.get("load_duration", 0) / 1e9,
            "gpu_memory_mib": self._gpu_memory()})


class Claude:
    """Claude through the Claude Code CLI, logged in as its owner: a new session for every question, in an empty
    folder, with a system prompt of our own and without tools, MCP servers, hooks, skills, commands, CLAUDE.md, memory
    or plugins other than the CLI's built-in ones. --bare would shut those out too, but it refuses the owner's login
    and takes only an API key, and there is none. What the CLI still adds is in docs/DECISIONS.md."""

    KEPT = ("HOME", "PATH", "LANG", "USER")

    def __init__(self, settings, system):
        self.cli = shutil.which(settings["cli"])
        if self.cli is None:
            raise Unavailable(f"there is no {settings['cli']} on the PATH. Install Claude Code and log in with it")
        self.model, self.effort, self.timeout, self.system = settings["model"], settings["effort"], \
            settings["timeout"], system

    def command(self):
        return [self.cli, "--print", "--model", self.model, "--effort", self.effort, "--system-prompt", self.system,
                "--tools", "", "--strict-mcp-config", "--safe-mode", "--setting-sources", "project",
                "--disable-slash-commands", "--no-session-persistence", "--input-format", "stream-json",
                "--output-format", "stream-json", "--verbose"]

    def environment(self):
        """Only what the CLI needs to run and to find its login. Nothing of the session that started it, and no key."""
        return {**{name: os.environ[name] for name in self.KEPT if name in os.environ},
                "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"}

    def facts(self):
        version = subprocess.run([self.cli, "--version"], capture_output=True, text=True, env=self.environment(),
                                 timeout=60, check=True).stdout.strip()
        return {"backend": "claude", "cli": self.cli, "version": version, "model": self.model, "effort": self.effort,
                "command": self.command(), "environment": sorted(self.environment())}

    @staticmethod
    def message(text, images):
        shown = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png(image)}}
                 for image in images]
        return json.dumps({"type": "user", "message": {"role": "user", "content": [*shown, {"type": "text",
                                                                                           "text": text}]},
                           "parent_tool_use_id": None, "session_id": ""}) + "\n"

    def __call__(self, text, images):
        with tempfile.TemporaryDirectory(prefix="judge-") as empty:
            done = subprocess.run(self.command(), input=self.message(text, images), capture_output=True, text=True,
                                  cwd=empty, env=self.environment(), timeout=self.timeout)
        lines = [json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")]
        start = next((line for line in lines if line.get("subtype") == "init"), {})
        result = next((line for line in lines if line.get("type") == "result"), None)
        if result is None or result.get("is_error"):
            said = (result or {}).get("result") or done.stderr.strip()[-2000:] or done.stdout.strip()[-2000:]
            raise RuntimeError(f"claude ended with code {done.returncode}: {said}")
        extra = {"tools": start.get("tools"), "MCP servers": start.get("mcp_servers"), "skills": start.get("skills"),
                 "commands": start.get("slash_commands"),
                 "plugins": [p.get("name") for p in start.get("plugins", []) if p.get("path") != "builtin"]}
        if not start or any(extra.values()):
            raise NotIsolated("the session was not shut off: " + "; ".join(f"{k} {v}" for k, v in extra.items() if v))
        usage = result.get("usage", {})
        return Reply(result["result"], {
            "backend": "claude", "version": start.get("claude_code_version"), "model": self.model,
            "effort": self.effort, "answered_by": sorted(result.get("modelUsage", {})),
            "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
            "cache_read_tokens": usage.get("cache_read_input_tokens"),
            "cache_write_tokens": usage.get("cache_creation_input_tokens"), "cost_usd": result.get("total_cost_usd"),
            "cli_seconds": result.get("duration_ms", 0) / 1000, "api_seconds": result.get("duration_api_ms", 0) / 1000,
            "turns": result.get("num_turns"), "session": start})


def backend(settings, system):
    """The `send` of a judge in the config, by its backend."""
    return {"ollama": Ollama, "claude": Claude}[settings["backend"]](settings, system)
