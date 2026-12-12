"""satoru: agent memory on this machine. ``start`` serves the writer model with mistral.rs, ``mcp`` is the MCP
server a harness launches over stdio, and ``remember`` stores one session, from a file or from a Claude Code
SessionEnd hook."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from satoru.chat import ChatClient
from satoru.claude_sessions import render_session
from satoru.mcp_server import MemoryServer, serve

HOME = Path(os.environ.get("SATORU_HOME") or Path.home() / ".satoru")
REPO = "the-Xy/satoru-ministral3-8b-GGUF"
MODEL_FILE = "model-Q4_K_M.gguf"
MODEL_FILES = ("tokenizer.json", "chat_template.jinja", MODEL_FILE)
PORT = 1234
# 16 GB Apple silicon gives Metal about 7 GB: the 5.2 GB model fits with an 8,192-token window, prefill in
# 1,024-token chunks and no paged-attention cache, which reserves its whole pool up front.
CONTEXT = 8192
PREFILL_CHUNK = 1024
SERVED_MODEL = "default"
# About 3,000 tokens of session, so the notes, the instructions and the answer fit in CONTEXT.
TRANSCRIPT_CHARS = 12000
WRITER_TIMEOUT = 900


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
    for candidate in (given, shutil.which("mistralrs"), str(HOME / "bin" / "mistralrs")):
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
        with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out, length=1 << 22)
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
    download_model(args.repo, args.models)
    process = subprocess.Popen(build_mistralrs_argv(resolve_mistralrs(args.mistralrs), args.models, args.port))
    try:
        wait_healthy(f"http://127.0.0.1:{args.port}", process)
        print(f"satoru: writer ready at http://127.0.0.1:{args.port}/v1 (Ctrl+C stops it)", flush=True)
        return process.wait()
    except KeyboardInterrupt:
        return 0
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=30)


def build_server(args: argparse.Namespace) -> MemoryServer:
    args.root.mkdir(parents=True, exist_ok=True)
    writer = ChatClient(args.writer_url, args.writer_model, timeout=WRITER_TIMEOUT, max_retries=1)
    return MemoryServer(args.root, writer)


def mcp(args: argparse.Namespace) -> int:
    serve(build_server(args), sys.stdin, sys.stdout)
    return 0


def remember(args: argparse.Namespace) -> int:
    if args.from_hook:
        return spawn_remember(json.load(sys.stdin), args)
    text = render_session(args.transcript, budget_chars=args.transcript_chars)
    if not text:
        print("satoru: the session holds nothing to remember")
        return 0
    print(build_server(args).remember(text))
    return 0


def spawn_remember(hook: dict, args: argparse.Namespace) -> int:
    """Start ``remember`` on the hook's transcript in a detached process and return at once, so the session ends
    without waiting for the writer; its output goes to ``$SATORU_HOME/remember.log``."""
    transcript = hook.get("transcript_path")
    if not transcript:
        print("satoru: the hook input names no transcript_path", file=sys.stderr)
        return 1
    HOME.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-m", "satoru.cli", "remember", "--transcript", transcript]
    argv += ["--root", str(args.root), "--writer-url", args.writer_url, "--writer-model", args.writer_model]
    with (HOME / "remember.log").open("a") as log:
        log.write(f"--- {time.strftime('%Y-%m-%d %H:%M:%S')} {transcript}\n")
        log.flush()
        subprocess.Popen(argv, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="satoru", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    up = commands.add_parser("start", help="download the writer if missing and serve it with mistral.rs")
    up.add_argument("--repo", default=REPO, help="Hugging Face model repo of the GGUF writer")
    up.add_argument("--models", type=Path, default=HOME / "models")
    up.add_argument("--mistralrs", help="path of the mistralrs binary")
    up.add_argument("--port", type=int, default=PORT)
    up.set_defaults(run=start)
    for name, run, text in (
        ("mcp", mcp, "the MCP server over stdio, for a harness to launch"),
        ("remember", remember, "store one session in the notes"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("--root", type=Path, default=HOME / "memory", help="the notes folder")
        command.add_argument("--writer-url", default=f"http://127.0.0.1:{PORT}/v1")
        command.add_argument("--writer-model", default=SERVED_MODEL)
        command.set_defaults(run=run)
    remember_args = commands.choices["remember"]
    source = remember_args.add_mutually_exclusive_group(required=True)
    source.add_argument("--transcript", type=Path, help="a Claude Code session file (.jsonl)")
    source.add_argument("--from-hook", action="store_true", help="read a SessionEnd hook's JSON on stdin")
    remember_args.add_argument("--transcript-chars", type=int, default=TRANSCRIPT_CHARS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
