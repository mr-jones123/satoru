"""satoru: agent memory on this machine. ``start`` serves the memory (MCP at /mcp) and the writer model (/v1) on
one local port; ``mcp`` bridges a stdio harness to it; ``remember``, ``recall`` and ``history`` use it from the
terminal, and ``remember --from-hook`` is the Claude Code SessionEnd hook."""

import argparse
import fcntl
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from satoru.chat import ChatClient
from satoru.claude_sessions import render_session
from satoru.comparator import DEFAULT_MODEL, MlxQwenComparator
from satoru.mcp import McpHandler, rpc_error
from satoru.memory import Memory, default_home
from satoru.server import SatoruServer

REPO = "go-geta/satoru-ministral3-8b-v2-GGUF"
MODEL_FILE = "model-Q4_K_M.gguf"
MODEL_FILES = ("tokenizer.json", "chat_template.jinja", MODEL_FILE)
PORT = 7272
URL = f"http://127.0.0.1:{PORT}"
# 16 GB Apple silicon gives Metal about 7 GB: the 5.2 GB model fits with an 8,192-token window, prefill in
# 1,024-token chunks and no paged-attention cache, which reserves its whole pool up front.
CONTEXT = 8192
PREFILL_CHUNK = 1024
SERVED_MODEL = "default"
# About 3,000 tokens of session, so the listing, the instructions and the ops fit in CONTEXT.
TRANSCRIPT_CHARS = 12000
WRITER_TIMEOUT = 900


def home() -> Path:
    return default_home()


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def build_mistralrs_argv(binary: str, models: Path, port: int) -> list[str]:
    """``mistralrs serve`` for the GGUF writer in ``models``, with the release's tokenizer and chat template."""
    return [
        binary, "serve", "--host", "127.0.0.1", "--port", str(port),
        "--max-seqs", "1", "--max-model-len", str(CONTEXT), "--max-num-batched-tokens", str(PREFILL_CHUNK),
        "--paged-attn", "off",
        "-m", str(models), "-f", MODEL_FILE,
        "-t", str(models / "tokenizer.json"), "-c", str(models / "chat_template.jinja"),
    ]  # fmt: skip


def resolve_mistralrs(given: str | None) -> str:
    """The mistral.rs binary: ``given``, else ``mistralrs`` on PATH, else ``$SATORU_HOME/bin/mistralrs``."""
    for candidate in (given, shutil.which("mistralrs"), str(home() / "bin" / "mistralrs")):
        if candidate and Path(candidate).is_file():
            return candidate
    raise SystemExit(
        "mistral.rs not found: install it (https://mistralrs.dev, the Metal build on a Mac) or pass --mistralrs PATH."
    )


def download_model(repo: str, models: Path) -> None:
    """Fetch each of ``MODEL_FILES`` from the Hugging Face model ``repo`` into ``models`` unless it is there; a file
    is written under a temporary name and renamed once complete. ``HF_TOKEN`` is sent when set."""
    models.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN", "")
    for name in MODEL_FILES:
        target = models / name
        if target.is_file():
            continue
        print(f"downloading {repo}/{name}", flush=True)
        request = urllib.request.Request(f"https://huggingface.co/{repo}/resolve/main/{name}")
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        partial = target.with_suffix(target.suffix + ".part")
        try:
            with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out, length=1 << 22)
        except urllib.error.HTTPError as err:
            partial.unlink(missing_ok=True)
            if err.code == 404:
                raise SystemExit(f"{repo} has no file {name} (HTTP 404): check --repo.") from None
            raise SystemExit(f"downloading {repo}/{name} failed with HTTP {err.code}.") from None
        partial.rename(target)


def wait_healthy(url: str, process: subprocess.Popen, timeout: float = 600) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise SystemExit(
                f"mistral.rs exited with {process.returncode}. If it says the model does not fit, Metal has too "
                "little free memory: close large apps, or raise its limit until the next restart with "
                "`sudo sysctl iogpu.wired_limit_mb=11000`."
            )
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=5):
                return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            time.sleep(2)
    raise SystemExit(f"mistral.rs not healthy after {timeout:.0f} s")


def start(args: argparse.Namespace) -> int:
    process = None
    upstream = None
    writer = None
    comparator = None

    if args.writer_url:
        upstream, model = args.writer_url.rstrip("/").removesuffix("/v1"), args.writer_model
        writer = ChatClient(f"{upstream}/v1", model, timeout=WRITER_TIMEOUT, max_retries=1)
    elif not args.no_model:
        comparator = MlxQwenComparator(args.model)
        print(f"satoru: loading MLX comparator {args.model}...", flush=True)
        comparator.load()

    memory = Memory(home(), writer=writer, comparator=comparator)
    server = SatoruServer(("127.0.0.1", args.port), McpHandler(memory), upstream)
    try:
        mode = f"comparator={args.model}" if comparator else (f"writer={upstream}" if upstream else "no-model")
        print(f"satoru: memory at http://127.0.0.1:{args.port}/mcp ({mode}; Ctrl+C stops)", flush=True)
        server.serve_forever()
        return 0
    except KeyboardInterrupt:
        return 0
    finally:
        server.server_close()
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait(timeout=30)


def post_mcp(url: str, line: str, timeout: float = 900) -> str | None:
    """POST one JSON-RPC message to ``{url}/mcp``; the response text, ``None`` for a notification."""
    request = urllib.request.Request(
        f"{url.rstrip('/')}/mcp", data=line.encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return None if response.status == 202 else response.read().decode()


def server_healthy(url: str, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=timeout) as response:
            return response.status == 200
    except (OSError, urllib.error.URLError):
        return False


def ensure_server_running(url: str, *, timeout: float = 90.0) -> bool:
    """If ``url`` is a local satoru server that is not yet listening, start it detached in the background (guarded by
    a lockfile so concurrent clients do not race) and wait until ``/health`` answers."""
    if server_healthy(url):
        return True
    parsed = urllib.parse.urlsplit(url)
    if parsed.hostname not in ("127.0.0.1", "localhost"):
        return False
    port = parsed.port or PORT
    home().mkdir(parents=True, exist_ok=True)
    with (home() / "server.start.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if server_healthy(url):
            return True
        argv = [sys.executable, "-m", "satoru.cli", "start", "--port", str(port)]
        with (home() / "server.log").open("a") as log:
            log.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} auto-starting satoru on port {port}\n")
            log.flush()
            proc = subprocess.Popen(argv, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if server_healthy(url):
                return True
            if proc.poll() is not None:
                return False
            time.sleep(0.25)
    return False


def mcp(args: argparse.Namespace) -> int:
    """Relay each stdin line to the server (auto-starting it locally if needed) and write its answer as one line."""
    if not getattr(args, "no_autostart", False):
        ensure_server_running(args.url)
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            reply = post_mcp(args.url, line)
        except OSError as err:
            try:
                msg_id = json.loads(line).get("id")
            except (json.JSONDecodeError, AttributeError):
                msg_id = None
            if msg_id is None:
                continue
            reply = json.dumps(
                rpc_error(msg_id, -32000, f"satoru is not running at {args.url} ({err}): run satoru start.")
            )
        if reply is not None:
            sys.stdout.write(json.dumps(json.loads(reply), ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0


def call_tool(url: str, name: str, arguments: dict) -> tuple[str, bool]:
    message = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    try:
        reply = json.loads(post_mcp(url, json.dumps(message)) or "{}")
    except OSError as err:
        return f"satoru is not running at {url} ({err}): run satoru start.", True
    if "error" in reply:
        return reply["error"]["message"], True
    result = reply["result"]
    return result["content"][0]["text"], result["isError"]


def _print_tool(url: str, name: str, arguments: dict) -> int:
    text, failed = call_tool(url, name, arguments)
    print(text, file=sys.stderr if failed else sys.stdout)
    return 1 if failed else 0


def remember(args: argparse.Namespace) -> int:
    if args.from_hook:
        return spawn_remember(json.load(sys.stdin), args)
    text = render_session(args.transcript, budget_chars=args.transcript_chars)
    if not text:
        print("satoru: the session holds nothing to remember")
        return 0
    return _print_tool(args.url, "remember", {"transcript": text})


def check(args: argparse.Namespace) -> int:
    return _print_tool(args.url, "check_memory", {"claims": args.claims})


def recall(args: argparse.Namespace) -> int:
    return _print_tool(args.url, "recall", {"query": args.query})


def history(args: argparse.Namespace) -> int:
    return _print_tool(args.url, "history", {"entity": args.entity})


def spawn_remember(hook: dict, args: argparse.Namespace) -> int:
    """Start ``remember`` on the hook's transcript in a detached process and return at once, so the session ends
    without waiting for the writer; its output goes to ``$SATORU_HOME/remember.log``."""
    transcript = hook.get("transcript_path")
    if not transcript:
        print("satoru: the hook input names no transcript_path", file=sys.stderr)
        return 1
    home().mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-m", "satoru.cli", "remember", "--transcript", transcript, "--url", args.url]
    with (home() / "remember.log").open("a") as log:
        log.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {transcript}\n")
        log.flush()
        subprocess.Popen(argv, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="satoru", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    up = commands.add_parser("start", help="serve the memory and the local MLX Qwen3 comparator on one local port")
    up.add_argument("--port", type=int, default=PORT)
    up.add_argument("--model", default=DEFAULT_MODEL, help="MLX Qwen3 model id for the non-generative comparator")
    up.add_argument("--no-model", action="store_true", help="start without loading a local comparator model (BM25 only)")
    up.add_argument("--repo", default=REPO, help="legacy Hugging Face GGUF writer repo")
    up.add_argument("--mistralrs", help="legacy path of the mistralrs binary")
    up.add_argument("--writer-url", help="optional OpenAI-compatible legacy writer URL")
    up.add_argument("--writer-model", default=SERVED_MODEL, help="the model name at --writer-url")
    up.set_defaults(run=start)
    for name, run, text in (
        ("mcp", mcp, "bridge a stdio MCP client to the running server"),
        ("check", check, "compare candidate claims against stored memory"),
        ("remember", remember, "scan one session transcript into pending review"),
        ("recall", recall, "print the memory rows that match a query"),
        ("history", history, "print every row about one entity, with hashes"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("--url", default=URL, help="the running satoru server")
        command.set_defaults(run=run)
    commands.choices["mcp"].add_argument(
        "--no-autostart", action="store_true", help="do not auto-start a local satoru server if none is running"
    )
    commands.choices["check"].add_argument("claims", nargs="+", help="one or more candidate claims to check")
    remember_args = commands.choices["remember"]
    source = remember_args.add_mutually_exclusive_group(required=True)
    source.add_argument("--transcript", type=Path, help="a Claude Code session file (.jsonl)")
    source.add_argument("--from-hook", action="store_true", help="read a SessionEnd hook's JSON on stdin")
    remember_args.add_argument("--transcript-chars", type=int, default=TRANSCRIPT_CHARS)
    commands.choices["recall"].add_argument("query")
    commands.choices["history"].add_argument("entity")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
