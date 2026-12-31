"""
Agent-friendly command-line client for the FPT Sovereign LLM Challenge portal.

Output is JSON when stdout is not a terminal (or with --json) and readable text otherwise; docs are always Markdown
unless --json is given. Nothing uses up a submission without a confirmation or --yes.

Exit codes: 0 ok, 1 error, 2 usage, 3 not logged in, 4 no submissions left or deadline passed,
5 confirmation required, 6 timed out.
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import io
import json
import os
import re
import struct
import subprocess
import sys
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import IntEnum
from html.parser import HTMLParser
from importlib.metadata import version
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

import httpx

SITE = "https://fptsovereignllm.github.io"
HOME = Path(os.environ.get("FPTC_HOME", "~/.config/fptc")).expanduser()
SESSION = HOME / "session.json"
CODE = re.compile(r"[A-Za-z0-9_-]{20,80}")
API_LINE = re.compile(r"""\bapi\s*:\s*["'](https://[^"']+)["']""")
VIETNAM = timezone(timedelta(hours=7))
PIECE = 16 * 2**20  # the page uploads in pieces of this size
UPLOAD_TRIES = 40
HTTP_TIMEOUT = httpx.Timeout(60, connect=5)
UPLOAD_TIMEOUT = httpx.Timeout(600, connect=5)
HARNESS, REPORT, WEIGHTS = "harness.json", "REPORT.md", "model.safetensors"
FILES = (HARNESS, REPORT, WEIGHTS)
DOCS = {"rules": "Rules", "kit": "Kit guide"}
FINISHED = {"scored", "rejected", "failed"}
STATUS_TEXT = {
    "checking": "checking the files",
    "queued": "in the queue",
    "running": "being graded",
    "scored": "graded",
    "rejected": "not valid, not counted",
    "failed": "problem on the organizers' side",
}
ENDPOINTS = [
    ("GET", "info", "public", "read", "Roles, number of submissions, contact"),
    ("GET", "leaderboard", "public", "read", "Leaderboard rows, reference rows, entries waiting"),
    ("GET", "me", "code", "read", "Deadline, quota, uploaded files, submissions with scores"),
    ("GET", "statement", "code", "read", "Rules and kit guide as HTML"),
    ("GET", "kit", "code", "read", "Applicant kit (ZIP)"),
    ("PUT", "files/{name}?offset&total&tag", "code", "write", "Upload one piece of a file (use `files upload`)"),
    ("DELETE", "files/{name}", "code", "write", "Remove an uploaded file"),
    ("POST", "submit", "code", "quota", "Submit the uploaded files"),
]
SIDE_EFFECTS = {
    "auth login": "writes the local session",
    "auth logout": "deletes the local session",
    "kit download": "writes the kit folder",
    "files upload": "replaces uploaded files on the personal page",
    "files remove": "removes an uploaded file from the personal page",
    "submissions create": "uploads files and uses one submission",
    "api call": "only GET; other methods have their own commands",
}
EXAMPLES = """examples:
  fptc auth login                      paste the personal code or link (hidden input)
  fptc status                          deadline, submissions left, uploaded files, results, rank
  fptc docs show rules                 rules as Markdown
  fptc kit download                    kit with the runner and practice cases, into ./kit
  fptc check entry                     validate an entry folder, without uploading anything
  fptc submissions create entry --dry-run
  fptc submissions create entry --yes --wait
  fptc commands --json                 machine-readable command catalog
"""


class ExitCode(IntEnum):
    OK = 0
    ERROR = 1
    USAGE = 2
    AUTH = 3
    QUOTA = 4
    CONFIRM = 5
    TIMEOUT = 6


class CliError(Exception):
    def __init__(self, message: str, code: ExitCode = ExitCode.ERROR, hint: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.hint = hint
        self.body: dict = {}


class Unreachable(CliError):
    """The server did not answer properly; trying again can help."""


@dataclass
class Result:
    data: Any
    text: str
    prefer_text: bool = False
    code: ExitCode = ExitCode.OK


# --- session and server ---------------------------------------------------------------


def load_session() -> dict[str, str]:
    return json.loads(SESSION.read_text()) if SESSION.exists() else {}


def save_session(session: dict[str, str]) -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    SESSION.touch(mode=0o600, exist_ok=True)
    SESSION.chmod(0o600)
    SESSION.write_text(json.dumps(session, indent=2) + "\n")


def parse_code(text: str) -> str:
    """The personal code, from the code itself or from the personal link."""
    code = re.sub(r"\s", "", text).split("#")[-1]
    if not CODE.fullmatch(code):
        raise CliError("This is not a complete personal code or link", ExitCode.USAGE, "Copy it from the email.")
    return code


class Transport(httpx.BaseTransport):
    """IPv4 first. Where IPv6 is configured but dead, httpx would wait for the timeout of every IPv6 address."""

    def __init__(self) -> None:
        self.ipv4 = httpx.HTTPTransport(local_address="0.0.0.0")
        self.any = httpx.HTTPTransport()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        try:
            return self.ipv4.handle_request(request)
        except (httpx.ConnectError, httpx.ConnectTimeout):  # nothing was sent yet, so this repeats no request
            return self.any.handle_request(request)


class Portal:
    def __init__(self, code: str | None = None) -> None:
        self.code = code or os.environ.get("FPTC_CODE") or load_session().get("code")
        self.http = httpx.Client(timeout=HTTP_TIMEOUT, transport=Transport())
        self._api: str | None = None

    @property
    def api(self) -> str:
        """The site names its server in config.js, and the address can change, so it is read every time."""
        if self._api is None:
            self._api = os.environ.get("FPTC_API") or self.discover()
            parts = urlsplit(self._api)
            if parts.scheme != "https" and parts.hostname not in {"127.0.0.1", "localhost"}:
                raise CliError("The personal code is only sent over https", ExitCode.USAGE)
        return self._api.rstrip("/")

    def discover(self) -> str:
        try:
            script = self.http.get(f"{SITE}/config.js").raise_for_status().text
        except httpx.HTTPError as error:
            raise Unreachable(f"The challenge site cannot be reached: {error}") from error
        found = API_LINE.search(script)
        if not found:
            raise Unreachable("The site names no server right now, so the challenge server is not running")
        return found[1]

    def request(self, method: str, path: str, *, auth: bool = True, **options: Any) -> httpx.Response:
        headers = {}
        if auth:
            if not self.code:
                raise CliError("Not logged in", ExitCode.AUTH, "Run `fptc auth login` with the code from your email.")
            headers["Authorization"] = f"Bearer {self.code}"
        url = f"{self.api}/api/{path}"
        try:
            response = self.http.request(method, url, headers=headers, **options)
        except httpx.HTTPError as error:
            self._api = None  # the address may have changed
            raise Unreachable(f"{method} {path}: no answer from the server ({type(error).__name__})") from error
        if response.is_success:
            return response
        body = body_of(response)
        reason = body.get("en") or body.get("error") or f"HTTP {response.status_code}"
        if response.status_code == httpx.codes.UNAUTHORIZED:
            raise CliError(f"The code was not accepted: {reason}", ExitCode.AUTH, "Run `fptc auth login`.")
        full = response.status_code == httpx.codes.INSUFFICIENT_STORAGE
        if response.status_code == httpx.codes.TOO_MANY_REQUESTS or (response.is_server_error and not full):
            self._api = None
            raise Unreachable(f"{method} {path}: {reason}")
        error = CliError(f"{method} {path}: {reason}")
        error.body = body
        raise error

    def get(self, path: str, *, auth: bool = True) -> Any:
        response = self.request("GET", path, auth=auth)
        try:
            return response.json()
        except ValueError as error:
            raise CliError(f"GET {path}: the answer is not JSON") from error

    def me(self) -> dict:
        return self.get("me")


def body_of(response: httpx.Response) -> dict:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


# --- formatting -----------------------------------------------------------------------


def when(seconds: float | None) -> str | None:
    return datetime.fromtimestamp(seconds, VIETNAM).isoformat(timespec="seconds") if seconds else None


def nice(stamp: str | None) -> str:
    """An ISO time as people read it. The portal works in Vietnam time."""
    if not stamp:
        return "-"
    moment = datetime.fromisoformat(stamp)
    return f"{moment.day} {moment:%b %Y, %H:%M}"


def model_name(base: str | None) -> str:
    """The short name that the site shows too."""
    return (base or "-").split("/")[-1].removeprefix("NVIDIA-Nemotron-Labs-").removesuffix("-BF16")


def style(text: str, code: str) -> str:
    """Colour for people only: never in a pipe, and off with NO_COLOR."""
    plain = not sys.stdout.isatty() or os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb"
    return text if plain else f"\x1b[{code}m{text}\x1b[0m"


BOLD, DIM, RED, GREEN, YELLOW = "1", "2", "31", "32", "33"


def span(seconds: float) -> str:
    minutes = int(seconds // 60)
    days, hours, minutes = minutes // 1440, minutes % 1440 // 60, minutes % 60
    return f"{days}d {hours}h" if days else f"{hours}h {minutes}m"


def size_text(size: int) -> str:
    for unit, scale in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if size >= scale:
            return f"{size / scale:.2f} {unit}"
    return f"{size} B"


def percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.0f}%"


def points(row: dict) -> str:
    if row.get("score") is None:
        return "-"
    spread = f" ± {row['sd']:.1f}" if (row.get("runs") or 1) > 1 and row.get("sd") is not None else ""
    return f"{row['score']:.1f}{spread}"


def table(header: list[str], rows: list[list[Any]], mark: int | None = None) -> str:
    """mark: the row to highlight"""
    if not rows:
        return "(none)"
    cells = [header, *([("-" if cell is None else str(cell)) for cell in row] for row in rows)]
    widths = [max(len(line[i]) for line in cells) for i in range(len(header))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(line, widths, strict=True)).rstrip() for line in cells]
    lines[0] = style(lines[0], DIM)
    if mark is not None:
        lines[mark + 1] = style(lines[mark + 1], GREEN)
    return "\n".join(lines)


class Markdown(HTMLParser):
    """The statement is HTML made from simple Markdown; this turns it back."""

    def __init__(self) -> None:
        super().__init__()
        self.out: list[str] = []
        self.row: list[str] = []
        self.lists: list[list] = []
        self.link = ""
        self.width = 0
        self.pre = self.cell = False

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in {"h1", "h2", "h3", "h4"}:
            self.out.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag == "pre":
            self.pre = True
            self.out.append("\n\n```\n")
        elif tag in {"p", "table"} and not self.lists:
            self.out.append("\n\n")
        elif tag in {"ul", "ol"}:
            self.lists.append([tag, 0])
            self.out.append("\n" if len(self.lists) == 1 else "")
        elif tag == "li" and self.lists:
            self.lists[-1][1] += 1
            mark = "-" if self.lists[-1][0] == "ul" else f"{self.lists[-1][1]}."
            self.out.append("\n" + "  " * (len(self.lists) - 1) + mark + " ")
        elif tag in {"td", "th"}:
            self.cell = True
            self.row.append("")
        elif tag == "br":
            self.add("\n")
        elif tag == "a":
            self.link = dict(attrs).get("href") or ""
            self.add("[")
        self.inline(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag == "pre":
            self.pre = False
            self.out.append("\n```")
        elif tag in {"ul", "ol"} and self.lists:
            self.lists.pop()
        elif tag in {"td", "th"}:
            self.cell = False
        elif tag == "tr":
            self.out.append("| " + " | ".join(cell.strip() for cell in self.row) + " |\n")
            self.width, self.row = len(self.row), []
        elif tag == "thead":
            self.out.append("|" + "---|" * self.width + "\n")
        elif tag == "a":
            self.add(f"]({self.link})")
        self.inline(tag)

    def inline(self, tag: str) -> None:
        if not self.pre:
            self.add({"strong": "**", "b": "**", "em": "*", "i": "*", "code": "`"}.get(tag, ""))

    def handle_data(self, data: str) -> None:
        self.add(data if self.pre else re.sub(r"\s+", " ", data) if data.strip() else " " * (" " in data))

    def add(self, text: str) -> None:
        if self.cell:
            self.row[-1] += text.replace("|", "\\|")
        else:
            self.out.append(text)


def markdown(html: str) -> str:
    parser = Markdown()
    parser.feed(html)
    parser.close()
    return re.sub(r"\n{3,}", "\n\n", "".join(parser.out)).strip() + "\n"


# --- entry checks ---------------------------------------------------------------------


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def kit_folder(given: str | None) -> Path:
    folder = Path(given or os.environ.get("FPTC_KIT") or load_session().get("kit") or "kit").expanduser().resolve()
    if not (folder / "run.py").is_file():
        raise CliError(f"No kit in {folder}", hint="Run `fptc kit download`, or name the folder with --kit.")
    return folder


def official_check(entry: Path, kit: Path) -> str | None:
    """The kit's own `run.py check`, so that the rules are those of the grader. Returns the problem, if any."""
    command = [sys.executable, "run.py", "check", "--entry", str(entry)]
    done = subprocess.run(
        command, cwd=kit, capture_output=True, encoding="utf8", errors="replace", timeout=60, check=False
    )
    if done.returncode == 0:
        return None
    return (done.stderr.strip().splitlines() or ["run.py check failed"])[-1].removeprefix("ValueError: ")


def weights_problem(path: Path) -> str | None:
    """A damaged or cut file, or types that are never accepted. Names and shapes need the base: see `run.py serve`."""
    size = path.stat().st_size
    try:
        with path.open("rb") as handle:
            length = struct.unpack("<Q", handle.read(8))[0]
            if length > min(size, 100_000_000):
                return "bad safetensors header"
            header = json.loads(handle.read(length))
        tensors = [value for key, value in header.items() if key != "__metadata__"]
        end = max((tensor["data_offsets"][1] for tensor in tensors), default=0)
    except (struct.error, ValueError, KeyError, TypeError, AttributeError):
        return "not a readable safetensors file"
    if not tensors:
        return "no tensors in the file"
    return None if 8 + length + end == size else "the file is cut off or has extra data"


def inspect(entry: Path, kit: Path, code: str | None, limits: dict[str, int] | None) -> dict:
    """Everything that can be checked without uploading."""
    if not entry.is_dir():
        raise CliError(
            f"No entry folder {entry}", ExitCode.USAGE, f"It needs {HARNESS} and {REPORT}; the kit has both."
        )
    files = {name: entry / name for name in FILES if (entry / name).is_file()}
    problems = [f"{name} is missing" for name in (HARNESS, REPORT) if name not in files]
    warnings = []
    for name, path in files.items():
        size = path.stat().st_size
        if not size:
            problems.append(f"{name} is empty")
        elif limits and size > limits[name]:
            problems.append(f"{name} is too large: {size_text(size)}, the limit is {size_text(limits[name])}")
    if HARNESS in files and (problem := official_check(entry, kit)):
        problems.append(f"{HARNESS}: {problem}")
    if REPORT in files:
        template = kit / REPORT
        if template.is_file() and template.read_bytes() == files[REPORT].read_bytes():
            problems.append(f"{REPORT} is still the empty template")
    for name in (HARNESS, REPORT):
        if code and name in files and code.encode() in files[name].read_bytes():
            problems.append(f"{name} contains your personal code")
    if WEIGHTS in files:
        if problem := weights_problem(files[WEIGHTS]):
            problems.append(f"{WEIGHTS}: {problem}")
        warnings.append("tensor names and shapes are not compared with the base here; `run.py serve` does that")
    extra = sorted(path.name for path in entry.iterdir() if path.name not in FILES and not path.name.startswith("."))
    if extra:
        warnings.append(f"not uploaded, the page takes only {', '.join(FILES)}: {', '.join(extra)}")
    policy = {}
    if HARNESS in files and not any(problem.startswith(HARNESS) for problem in problems):
        policy = json.loads(files[HARNESS].read_text(encoding="utf8"))
    return {
        "ok": not problems,
        "entry": str(entry),
        "base": policy.get("base"),
        "weights": policy.get("weights"),
        "files": {name: {"size": path.stat().st_size, "sha256": sha256(path)} for name, path in files.items()},
        "problems": problems,
        "warnings": warnings,
    }


def inspect_text(report: dict) -> str:
    verdict = style("OK", GREEN) if report["ok"] else style("NOT VALID", RED)
    lines = [f"{style('Entry', BOLD)} {report['entry']}: {verdict}"]
    if report["base"]:
        lines.append(f"  {report['base']}, {report['weights']} weights")
    lines += [f"  {name}  {size_text(f['size'])}  sha256 {f['sha256']}" for name, f in report["files"].items()]
    lines += [f"  {style('problem:', RED)} {problem}" for problem in report["problems"]]
    return "\n".join(lines + [f"  {style('note:', YELLOW)} {warning}" for warning in report["warnings"]])


# --- uploads --------------------------------------------------------------------------


def tag_of(path: Path) -> str:
    """The page's own tag (size and modification time), so an upload can move between the browser and here."""
    stat = path.stat()
    return f"{stat.st_size}-{stat.st_mtime_ns // 1_000_000}"


def is_uploaded(path: Path, have: dict | None) -> bool:
    size = path.stat().st_size
    return bool(have) and have.get("tag") == tag_of(path) and have["size"] == have["total"] == size


def upload(portal: Portal, name: str, path: Path, have: dict | None) -> None:
    """Sends pieces, continues where the server says, and waits out lost connections."""
    size, tag = path.stat().st_size, tag_of(path)
    resumable = bool(have) and have.get("tag") == tag and have.get("total") == size and have["size"] < size
    at, fails = have["size"] if resumable else 0, 0
    with path.open("rb") as handle:
        while at < size:
            handle.seek(at)
            query = {"offset": at, "total": size, "tag": tag}
            piece = handle.read(PIECE)
            try:
                response = portal.request("PUT", f"files/{name}", params=query, content=piece, timeout=UPLOAD_TIMEOUT)
                reached = body_of(response).get("size")
            except Unreachable as error:
                reached, problem = None, str(error)
            except CliError as error:
                if error.body.get("error") != "offset":
                    raise
                reached, problem = error.body.get("size"), "the server asked for another position"
            else:
                problem = "the server did not confirm the piece"
            if isinstance(reached, int) and 0 <= reached <= size and reached > at:
                at, fails = reached, 0
                progress(name, at, size)
                continue
            fails += 1
            if fails > UPLOAD_TRIES:
                raise CliError(
                    f"Upload of {name} stopped at {size_text(at)}: {problem}", hint="Run it again to resume."
                )
            if isinstance(reached, int) and 0 <= reached < at:
                at = reached
            pause = min(30, 2**fails)
            say(f"{name}: {problem}, trying again in {pause} s")
            time.sleep(pause)
    if tag_of(path) != tag:
        raise CliError(f"{path} changed during the upload", hint="Upload it again.")


def progress(name: str, at: int, size: int) -> None:
    if not sys.stderr.isatty():
        return say(f"{name}: {size_text(at)} of {size_text(size)}")
    done = 24 * at // size
    line = f"\r{name}  [{'#' * done}{'.' * (24 - done)}] {100 * at // size:3}%  {size_text(at)} of {size_text(size)}"
    print(f"{line}\x1b[K", end="\n" if at == size else "", file=sys.stderr, flush=True)
    return None


def say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def require_open(me: dict) -> None:
    if me["expired"]:
        raise CliError(f"The deadline passed on {when(me['deadline'])}", ExitCode.QUOTA)
    if not me["open"]:
        raise CliError(f"All {me['allowed']} submissions are used", ExitCode.QUOTA)


def confirm(args: argparse.Namespace, question: str) -> None:
    if args.yes:
        return
    if sys.stdin.isatty() and sys.stderr.isatty():
        print(f"{question} [y/N] ", end="", file=sys.stderr, flush=True)
        if sys.stdin.readline().strip().lower() in {"y", "yes"}:
            return
        raise CliError("Cancelled", ExitCode.CONFIRM)
    raise CliError("Confirmation required", ExitCode.CONFIRM, "Re-run with --yes, or use --dry-run to preview.")


# --- commands -------------------------------------------------------------------------


def numbered(me: dict) -> list[dict]:
    rows = []
    for number, row in enumerate(me["submissions"], 1):
        rows.append({"number": number, **row, "submitted": when(row.get("submitted"))})
    return rows


def files_data(me: dict) -> list[dict]:
    rows = []
    for name in FILES:
        have = me["files"].get(name)
        state = "none" if not have else "complete" if have["size"] == have["total"] else "partial"
        rows.append({"name": name, "state": state, "size": have and have["size"], "total": have and have["total"]})
    return rows


def files_text(rows: list[dict]) -> str:
    cells = [[r["name"], r["state"], size_text(r["size"]) if r["size"] is not None else None] for r in rows]
    return table(["file", "uploaded", "size"], cells)


def submissions_text(rows: list[dict]) -> str:
    header = ["#", "status", "score", "code", "math", "agent", "base", "weights", "submitted"]
    cells = [
        [
            row["number"],
            progress_text(row),
            points(row),
            *(percent(row.get(track)) for track in ("code", "math", "agent")),
            model_name(row.get("base")),
            row.get("weights"),
            nice(row["submitted"]),
        ]
        for row in rows
    ]
    return "\n".join([table(header, cells), *(f"#{r['number']}: {r['why']}" for r in rows if r.get("why"))])


def progress_text(row: dict) -> str:
    text = STATUS_TEXT.get(row["status"], row["status"])
    if (row.get("of") or 0) > 1:
        text += f", run {row.get('run')} of {row['of']}"
    if row.get("ahead"):
        text += f", {row['ahead']} ahead"
    return text


def cmd_login(args: argparse.Namespace) -> Result:
    if args.stdin or not sys.stdin.isatty():
        text = sys.stdin.readline()
    else:
        text = getpass.getpass("Personal code or link (hidden): ")
    portal = Portal(parse_code(text))
    me = portal.me()
    save_session({**load_session(), "code": portal.code, "nickname": me["nickname"]})
    data = {"logged_in": True, "application": me["code"], "nickname": me["nickname"], "session": str(SESSION)}
    return Result(data, f"Logged in as {me['nickname']} ({me['code']}). Next: `fptc status`, `fptc kit download`")


def cmd_auth_status(_: argparse.Namespace) -> Result:
    me = Portal().me()
    data = {"logged_in": True, "application": me["code"], "nickname": me["nickname"], "role": me["role"]}
    return Result(data, f"Logged in as {me['nickname']} ({me['code']}, {me['role']})")


def cmd_logout(_: argparse.Namespace) -> Result:
    session = load_session()
    session.pop("code", None)
    session.pop("nickname", None)
    save_session(session)
    return Result({"logged_in": False}, "The personal code was removed from this machine")


def ranked(portal: Portal, nickname: str) -> dict | None:
    rows = portal.get("leaderboard", auth=False)["rows"]
    return next((row for row in rows if row["nickname"] == nickname), None)


def cmd_status(_: argparse.Namespace) -> Result:
    portal = Portal()
    me = portal.me()
    row = ranked(portal, me["nickname"])
    left = max(0, me["deadline"] - me["now"])
    data = {
        "application": me["code"],
        "nickname": me["nickname"],
        "role": me["role"],
        "deadline": when(me["deadline"]),
        "hours_left": round(left / 3600, 1),
        "submissions_used": me["used"],
        "submissions_allowed": me["allowed"],
        "open": me["open"],
        "rank": row and row["rank"],
        "best_score": row and row["score"],
        "files": files_data(me),
        "submissions": numbered(me),
    }
    rank = f"rank {row['rank']}, {points(row)} of 100 points" if row else "not on the leaderboard yet"
    remaining = f"{span(left)} left" if left else "passed"
    urgent = RED if left < 86400 else GREEN
    text = [
        f"{style(me['nickname'], BOLD)}  {me['role']}, application {me['code']}",
        "",
        f"Rank         {rank}",
        f"Deadline     {nice(data['deadline'])} Vietnam time, {style(remaining, urgent)}",
        f"Submissions  {me['used']} of {me['allowed']} used, your best score counts",
        "",
        style("Files on your page", BOLD),
        files_text(data["files"]),
        "",
        style("Submissions", BOLD),
        submissions_text(data["submissions"]) if data["submissions"] else "Nothing submitted yet",
    ]
    return Result(data, "\n".join(text))


def cmd_info(_: argparse.Namespace) -> Result:
    data = Portal().get("info", auth=False)
    return Result(data, "\n".join(f"{key}: {value}" for key, value in data.items()))


def cmd_leaderboard(args: argparse.Namespace) -> Result:
    portal = Portal()
    board = portal.get("leaderboard", auth=False)
    rows = board["rows"]
    if args.me:
        nickname = portal.me()["nickname"]
        rows = [row for row in rows if row["nickname"] == nickname]
    if args.nickname:
        rows = [row for row in rows if args.nickname.lower() in row["nickname"].lower()]
    rows = [{**row, "graded": when(row.get("graded"))} for row in rows[: args.limit]]
    references = [] if args.me or args.nickname else board.get("references", [])
    data = {"total": len(board["rows"]), "waiting": board.get("waiting"), "rows": rows, "references": references}
    header = ["rank", "nickname", "score", "code", "math", "agent", "entries", "base", "weights"]
    cells = [
        [
            row.get("rank", "ref"),
            row.get("nickname") or row.get("name"),
            points(row),
            *(percent(row.get(track)) for track in ("code", "math", "agent")),
            row.get("submissions"),
            model_name(row.get("base")),
            row.get("weights"),
        ]
        for row in [*rows, *references]
    ]
    mine = load_session().get("nickname")
    mark = next((i for i, row in enumerate(rows) if row["nickname"] == mine), None)
    if not cells:
        return Result(data, "No such applicant on the leaderboard")
    footer = f"{len(rows)} of {data['total']} applicants shown, waiting to be graded: {data['waiting']}"
    return Result(data, f"{table(header, cells, mark)}\n\n{footer}")


def cmd_docs_list(_: argparse.Namespace) -> Result:
    data = [{"name": name, "title": title} for name, title in DOCS.items()]
    return Result(data, table(["name", "title"], [[row["name"], row["title"]] for row in data]))


def cmd_docs_show(args: argparse.Namespace) -> Result:
    pages = Portal().get("statement")
    names = list(DOCS) if args.name == "all" else [args.name]
    data = {name: markdown(pages[name]) for name in names}
    return Result(data, "\n".join(data.values()).rstrip(), prefer_text=True)


def fetch_kit(portal: Portal) -> tuple[dict[str, bytes], str]:
    """The kit's files, without the folder that the ZIP wraps around them."""
    raw = portal.request("GET", "kit").content
    files = {}
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            for item in archive.infolist():
                parts = PurePosixPath(item.filename).parts
                if item.is_dir():
                    continue
                if len(parts) < 2 or ".." in parts or parts[0] == "/" or "\\" in item.filename:
                    raise CliError(f"Unexpected path in the kit: {item.filename}")
                files["/".join(parts[1:])] = archive.read(item)
    except zipfile.BadZipFile as error:
        raise CliError("The kit is not a readable ZIP file") from error
    return files, hashlib.sha256(raw).hexdigest()


def compare_kit(files: dict[str, bytes], folder: Path) -> dict[str, list[str]]:
    missing = [name for name in files if not (folder / name).is_file()]
    changed = [name for name in files if name not in missing and (folder / name).read_bytes() != files[name]]
    return {"changed": sorted(changed), "missing": sorted(missing)}


def cmd_kit_download(args: argparse.Namespace) -> Result:
    folder = Path(args.out).expanduser().resolve()
    files, digest = fetch_kit(Portal())
    difference = compare_kit(files, folder)
    if difference["changed"] and not args.force:
        raise CliError(
            f"{folder} has files that differ from the server's kit: {', '.join(difference['changed'])}",
            ExitCode.CONFIRM,
            "Use --force to overwrite them, or --out for another folder.",
        )
    for name, content in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    save_session({**load_session(), "kit": str(folder)})
    data = {"folder": str(folder), "zip_sha256": digest, "files": sorted(files), "overwritten": difference["changed"]}
    return Result(data, f"{len(files)} files in {folder}\n" + "\n".join(f"  {name}" for name in sorted(files)))


def cmd_kit_status(args: argparse.Namespace) -> Result:
    folder = kit_folder(args.kit)
    files, digest = fetch_kit(Portal())
    data = {"folder": str(folder), "zip_sha256": digest, **compare_kit(files, folder)}
    data["same"] = not data["changed"] and not data["missing"]
    lines = [f"{kind}: {name}" for kind in ("changed", "missing") for name in data[kind]]
    return Result(data, "\n".join(lines) or f"{folder} is the same as the server's kit")


def cmd_check(args: argparse.Namespace) -> Result:
    code = Portal().code
    report = inspect(Path(args.entry).expanduser().resolve(), kit_folder(args.kit), code, None)
    return Result(report, inspect_text(report), code=ExitCode.OK if report["ok"] else ExitCode.ERROR)


def cmd_files_list(_: argparse.Namespace) -> Result:
    rows = files_data(Portal().me())
    return Result(rows, files_text(rows))


def cmd_files_upload(args: argparse.Namespace) -> Result:
    paths = [Path(path).expanduser().resolve() for path in args.paths]
    for path in paths:
        if path.name not in FILES:
            raise CliError(f"{path.name}: the page takes only {', '.join(FILES)}", ExitCode.USAGE)
        if not path.is_file() or not path.stat().st_size:
            raise CliError(f"{path} is missing or empty", ExitCode.USAGE)
    portal = Portal()
    me = portal.me()
    require_open(me)
    for path in paths:
        if path.stat().st_size > me["limits"][path.name]:
            raise CliError(f"{path.name} is larger than {size_text(me['limits'][path.name])}", ExitCode.USAGE)
    send_files(portal, me, {path.name: path for path in paths})
    rows = files_data(portal.me())
    return Result(rows, files_text(rows))


def send_files(portal: Portal, me: dict, files: dict[str, Path]) -> None:
    for name, path in files.items():
        if is_uploaded(path, me["files"].get(name)):
            say(f"{name}: already uploaded")
        else:
            upload(portal, name, path, me["files"].get(name))


def cmd_files_remove(args: argparse.Namespace) -> Result:
    portal = Portal()
    portal.request("DELETE", f"files/{args.name}")
    rows = files_data(portal.me())
    return Result(rows, files_text(rows))


def cmd_submissions_list(_: argparse.Namespace) -> Result:
    rows = numbered(Portal().me())
    return Result(rows, submissions_text(rows))


def pick(me: dict, number: int | None) -> dict:
    rows = numbered(me)
    if not rows:
        raise CliError("Nothing has been submitted yet", hint="Start with `fptc submissions create ENTRY --dry-run`.")
    if number is None:
        return rows[-1]
    if not 1 <= number <= len(rows):
        raise CliError(f"There is no submission {number}, only 1 to {len(rows)}", ExitCode.USAGE)
    return rows[number - 1]


def submission_text(row: dict) -> str:
    lines = [submissions_text([row])]
    lines += [
        f"sha256 {name}: {row[key]}"
        for key, name in (("harness_sha", HARNESS), ("weights_sha", WEIGHTS))
        if row.get(key)
    ]
    return "\n".join(lines)


def cmd_submissions_show(args: argparse.Namespace) -> Result:
    row = pick(Portal().me(), args.number)
    return Result(row, submission_text(row))


def wait_for(portal: Portal, number: int | None, timeout: float, interval: float) -> Result:
    end, last = time.monotonic() + timeout, ""
    row: dict = {}
    while True:
        try:
            row = pick(portal.me(), number)
            number = row["number"]
            state = progress_text(row)
        except Unreachable as error:
            state = str(error)
        if row.get("status") in FINISHED:
            code = ExitCode.OK if row["status"] == "scored" else ExitCode.ERROR
            return Result(row, submission_text(row), code=code)
        if state != last:
            say(f"{datetime.now(VIETNAM):%H:%M} submission {number or ''}: {state}")
            last = state
        if time.monotonic() + interval > end:
            raise CliError(f"Not finished after {span(timeout)}: {state}", ExitCode.TIMEOUT, "Run the wait again.")
        time.sleep(interval)


def cmd_submissions_wait(args: argparse.Namespace) -> Result:
    return wait_for(Portal(), args.number, args.timeout * 60, args.interval)


def cmd_submissions_create(args: argparse.Namespace) -> Result:
    entry = Path(args.entry).expanduser().resolve()
    portal = Portal()
    me = portal.me()
    require_open(me)
    report = inspect(entry, kit_folder(args.kit), portal.code, me["limits"])
    stale = [name for name in me["files"] if name not in report["files"]]
    report["problems"] += [f"{name} is on your page but not in the entry: `fptc files remove {name}`" for name in stale]
    report["ok"] = not report["problems"]
    report["submissions_left"] = me["allowed"] - me["used"]
    if not report["ok"]:
        return Result({**report, "submitted": False}, inspect_text(report), code=ExitCode.ERROR)
    if args.dry_run:
        text = f"{inspect_text(report)}\nDry run: nothing was uploaded. {report['submissions_left']} submissions left."
        return Result({**report, "submitted": False, "dry_run": True}, text)
    say(inspect_text(report))
    confirm(args, f"Submit? This uses 1 of {report['submissions_left']} submissions and cannot be undone.")
    send_files(portal, me, {name: entry / name for name in report["files"]})
    now = portal.me()
    incomplete = [name for name in report["files"] if not is_uploaded(entry / name, now["files"].get(name))]
    changed = [name for name, file in report["files"].items() if sha256(entry / name) != file["sha256"]]
    if incomplete or changed:
        raise CliError(f"Not submitted, files changed or are incomplete: {', '.join({*incomplete, *changed})}")
    try:
        portal.request("POST", "submit")
    except Unreachable as error:  # never repeated: the first request may have arrived
        raise CliError(f"{error}. It may have been submitted anyway.", hint="Check `fptc submissions list`.") from error
    number = len(portal.me()["submissions"])
    say(f"Submitted as number {number}")
    if args.wait:
        return wait_for(portal, number, args.timeout * 60, args.interval)
    row = pick(portal.me(), number)
    return Result(row, submission_text(row))


def cmd_api_endpoints(_: argparse.Namespace) -> Result:
    keys = ("method", "path", "auth", "effect", "description")
    return Result(
        [dict(zip(keys, row, strict=True)) for row in ENDPOINTS], table(list(keys), [list(r) for r in ENDPOINTS])
    )


def cmd_api_call(args: argparse.Namespace) -> Result:
    public = {path for _, path, auth, _, _ in ENDPOINTS if auth == "public"}
    data = Portal().get(args.path.strip("/"), auth=args.path.strip("/") not in public)
    return Result(data, json.dumps(data, ensure_ascii=False, indent=2))


def cmd_commands(_: argparse.Namespace) -> Result:
    data = {"commands": catalog(build_parser()), "exit_codes": {code.name.lower(): int(code) for code in ExitCode}}
    rows = [[row["command"], row["help"], row["side_effect"]] for row in data["commands"]]
    return Result(data, table(["command", "what it does", "side effect"], rows))


def catalog(parser: argparse.ArgumentParser, prefix: str = "") -> list[dict]:
    rows = []
    for action in parser._actions:  # argparse has no public way to list subcommands
        if not isinstance(action, argparse._SubParsersAction):
            continue
        helps = {choice.dest: choice.help for choice in action._choices_actions}
        for name, child in action.choices.items():
            command = f"{prefix}{name}"
            nested = catalog(child, f"{command} ")
            arguments = [
                {
                    "name": " ".join(a.option_strings) or a.dest,
                    "help": a.help,
                    "choices": a.choices,
                    "default": a.default,
                }
                for a in child._actions
                if a.dest not in {"help", "json", "text"}
            ]
            leaf = {"command": command, "help": helps[name], "arguments": arguments}
            rows += nested or [{**leaf, "side_effect": SIDE_EFFECTS.get(command)}]
    return rows


# --- command line ---------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    output = argparse.ArgumentParser(add_help=False)
    group = output.add_mutually_exclusive_group()
    hidden = argparse.SUPPRESS  # so that the options work before and after the command
    group.add_argument(
        "--json", action="store_true", default=hidden, help="JSON output (the default when stdout is not a terminal)"
    )
    group.add_argument("--text", action="store_true", default=hidden, help="human-readable output")
    root = argparse.ArgumentParser(
        prog="fptc",
        description="FPT Sovereign LLM Challenge from the terminal: rules, kit, submissions and scores (unofficial).",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        parents=[output],
    )
    root.add_argument("--version", action="version", version=f"fptc {version('fptc')}")
    root.set_defaults(help_of=root)
    top = root.add_subparsers(title="commands", metavar="COMMAND")

    def add(parent: Any, name: str, run: Callable, text: str) -> argparse.ArgumentParser:
        parser = parent.add_parser(name, help=text, description=text, parents=[output])
        parser.set_defaults(run=run)
        return parser

    def group_of(name: str, text: str) -> Any:
        parser = top.add_parser(name, help=text, description=text)
        parser.set_defaults(help_of=parser)
        return parser.add_subparsers(title="commands", metavar="COMMAND")

    def add_kit(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--kit", help="kit folder (default: $FPTC_KIT, else the last download, else ./kit)")

    def add_wait(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--timeout", type=float, default=360, help="most minutes to wait (default 360)")
        parser.add_argument("--interval", type=float, default=30, help="seconds between requests (default 30)")

    add(top, "status", cmd_status, "Deadline, submissions left, uploaded files, results and rank")
    add(top, "info", cmd_info, "Public facts about the challenge")
    board = add(top, "leaderboard", cmd_leaderboard, "Public leaderboard")
    board.add_argument("--limit", type=int, default=20, help="most rows (default 20)")
    board.add_argument("--me", action="store_true", help="only your row")
    board.add_argument("--nickname", help="only nicknames that contain this text")

    docs = group_of("docs", "Rules and kit guide")
    add(docs, "list", cmd_docs_list, "Names of the documents")
    show = add(docs, "show", cmd_docs_show, "One document as Markdown")
    show.add_argument("name", choices=[*DOCS, "all"])

    kit = group_of("kit", "Applicant kit: runner and practice cases")
    download = add(kit, "download", cmd_kit_download, "Download and unpack the kit")
    download.add_argument("--out", default="kit", help="folder (default ./kit)")
    download.add_argument("--force", action="store_true", help="overwrite files that you changed")
    add_kit(add(kit, "status", cmd_kit_status, "Compare your kit with the server's"))

    check = add(top, "check", cmd_check, "Validate an entry folder without uploading")
    check.add_argument("entry", nargs="?", default="entry", help="folder with harness.json and REPORT.md")
    add_kit(check)

    files = group_of("files", "Files on your personal page, before you submit")
    add(files, "list", cmd_files_list, "What is uploaded")
    add(files, "upload", cmd_files_upload, "Upload or replace files; continues an interrupted upload").add_argument(
        "paths", nargs="+", help=" or ".join(FILES)
    )
    add(files, "remove", cmd_files_remove, "Remove an uploaded file").add_argument("name", choices=FILES)

    subs = group_of("submissions", "Submissions and scores")
    add(subs, "list", cmd_submissions_list, "All your submissions")
    add(subs, "show", cmd_submissions_show, "One submission").add_argument("number", type=int, nargs="?")
    wait = add(subs, "wait", cmd_submissions_wait, "Wait until a submission is graded")
    wait.add_argument("number", type=int, nargs="?", help="default: the last one")
    add_wait(wait)
    create = add(subs, "create", cmd_submissions_create, "Check, upload and submit an entry folder")
    create.add_argument("entry", nargs="?", default="entry", help="folder with harness.json and REPORT.md")
    create.add_argument("--dry-run", action="store_true", help="only check, upload nothing")
    create.add_argument("-y", "--yes", action="store_true", help="submit without asking (required without a terminal)")
    create.add_argument("--wait", action="store_true", help="wait for the score")
    add_wait(create)
    add_kit(create)

    auth = group_of("auth", "Your personal code")
    login = add(auth, "login", cmd_login, "Save your personal code after testing it")
    login.add_argument("--stdin", action="store_true", help="read the code or link from standard input")
    add(auth, "status", cmd_auth_status, "Whether the saved code works")
    add(auth, "logout", cmd_logout, "Forget the saved code")

    api = group_of("api", "Direct access to the server")
    add(api, "endpoints", cmd_api_endpoints, "Every known endpoint")
    add(api, "call", cmd_api_call, "GET an endpoint that answers with JSON").add_argument(
        "path", help="for example: me"
    )
    add(top, "commands", cmd_commands, "Catalog of commands, arguments and side effects")
    return root


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf8")  # Vietnamese names on Windows
    args = build_parser().parse_args(argv)
    if not hasattr(args, "run"):
        args.help_of.print_help()
        return int(ExitCode.OK)
    tty, as_json, as_text = sys.stdout.isatty(), hasattr(args, "json"), hasattr(args, "text")
    try:
        result = args.run(args)
    except CliError as error:
        if as_text or (tty and not as_json):
            hint = f"\n{style('hint:', YELLOW)} {error.hint}" if error.hint else ""
            say(f"{style('error:', RED)} {error}{hint}")
        else:
            body = {"message": str(error), "exit_code": int(error.code), "hint": error.hint}
            say(json.dumps({"error": body}, ensure_ascii=False))
        return int(error.code)
    except KeyboardInterrupt:
        say("\nStopped")
        return 130
    as_text = as_text or (not as_json and (tty or result.prefer_text))
    print(result.text if as_text else json.dumps(result.data, ensure_ascii=False, indent=2))
    return int(result.code)


if __name__ == "__main__":
    sys.exit(main())
