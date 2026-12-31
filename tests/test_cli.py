"""Runs the commands against a mock of the challenge server."""

import hashlib
import io
import json
import struct
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from fptc import cli

CODE = "TESTCODE_0123456789-abcdef"
RUN_PY = """import json, sys
from pathlib import Path
p = json.loads((Path(sys.argv[3]) / 'harness.json').read_text())
if p.get('bad'): raise ValueError('harness needs exactly: base')
"""


class Server:
    def __init__(self):
        self.files, self.blobs, self.submissions, self.log = {}, {}, [], []
        self.used, self.expired, self.fail_puts, self.lose_submit, self.polls = 0, False, 0, False, 0

    def me(self):
        self.polls += 1
        if self.submissions and self.submissions[-1]["status"] == "queued" and self.polls > 4:
            self.submissions[-1].update(status="scored", score=41.5, sd=2.0, runs=3, code=0.3, math=0.5, agent=0.4)
        return {
            "code": "ABC123", "name": "Test", "nickname": "tester", "role": "AI Engineer", "deadline": 2e9, "now": 1.9e9,
            "expired": self.expired, "allowed": 5, "used": self.used, "open": self.used < 5 and not self.expired,
            "files": self.files, "limits": {"harness.json": 64000, "REPORT.md": 400000, "model.safetensors": 10**9},
            "submissions": self.submissions,
        }  # fmt: skip


def kit_zip(**extra):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for name, text in {"run.py": RUN_PY, "REPORT.md": "template", **extra}.items():
            archive.writestr(name if name.startswith("..") else f"Kit/{name}", text)
    return out.getvalue()


@pytest.fixture
def server(tmp_path, monkeypatch):
    state = Server()
    state.kit = kit_zip()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, status, body):
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def handle_any(self):
            url = urlsplit(self.path)
            path, body = url.path.removeprefix("/api/"), self.rfile.read(int(self.headers.get("Content-Length") or 0))
            state.log.append((self.command, path))
            if path == "leaderboard":
                row = {"nickname": "tester", "score": 41.5, "sd": 2.0, "runs": 3, "rank": 7, "base": "a/b"}
                return self.send(200, {"rows": [row], "references": [], "waiting": 1})
            if self.headers.get("Authorization") != f"Bearer {CODE}":
                return self.send(401, {"error": "code", "en": "Unknown code", "vi": ""})
            if path == "me":
                return self.send(200, state.me())
            if path == "kit":
                return self.send(200, state.kit)
            if path == "statement":
                return self.send(200, {"rules": "<h2>Rules</h2><p>Be <strong>fair</strong></p>", "kit": "<h2>Kit</h2>"})
            if path == "submit":
                state.used += 1
                state.polls = 0
                digest = hashlib.sha256(state.blobs["harness.json"]).hexdigest()
                state.submissions.append({"status": "queued", "submitted": 1.9e9, "base": "a/b", "harness_sha": digest})
                state.files = {}
                return self.send(502 if state.lose_submit else 200, {})
            name = path.removeprefix("files/")
            if self.command == "DELETE":
                state.files.pop(name, None)
                return self.send(200, {})
            if state.fail_puts:
                state.fail_puts -= 1
                return self.send(503, b"tunnel down")
            query = {key: value[0] for key, value in parse_qs(url.query).items()}
            offset, total = int(query["offset"]), int(query["total"])
            have = state.blobs.get(name, b"") if offset else b""
            if offset != len(have):
                return self.send(409, {"error": "offset", "size": len(have)})
            state.blobs[name] = have + body
            state.files[name] = {"size": len(have + body), "total": total, "tag": query["tag"]}
            return self.send(200, {"size": len(have + body)})

        do_GET = do_PUT = do_POST = do_DELETE = handle_any

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setenv("FPTC_API", f"http://127.0.0.1:{http.server_port}")
    monkeypatch.setenv("FPTC_CODE", CODE)
    monkeypatch.delenv("FPTC_KIT", raising=False)
    monkeypatch.setattr(cli, "HOME", tmp_path / "home")
    monkeypatch.setattr(cli, "SESSION", tmp_path / "home" / "session.json")
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    monkeypatch.chdir(tmp_path)
    yield state
    http.shutdown()


@pytest.fixture
def entry(server, tmp_path, capsys):
    assert cli.main(["kit", "download"]) == 0
    capsys.readouterr()
    folder = tmp_path / "entry"
    folder.mkdir()
    (folder / "harness.json").write_text('{"base": "a/b", "weights": "base"}')
    (folder / "REPORT.md").write_text("my report")
    return folder


def run(capsys, *argv):
    code = cli.main(list(argv))
    out, err = capsys.readouterr()
    return code, json.loads(out) if out.startswith(("{", "[")) else out, err


def weights(path, data=b"\0" * 8):
    head = json.dumps({"w": {"dtype": "BF16", "shape": [4], "data_offsets": [0, 8]}}).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head + data)


def submits(server):
    return server.log.count(("POST", "submit"))


def test_login_accepts_a_link_and_protects_the_file(server, monkeypatch, capsys):
    monkeypatch.delenv("FPTC_CODE")
    monkeypatch.setattr(cli.sys, "stdin", io.StringIO(f"https://example.org/entry.html#{CODE}\n"))
    code, data, _ = run(capsys, "auth", "login", "--stdin")
    assert (code, data["logged_in"]) == (0, True)
    assert cli.SESSION.stat().st_mode & 0o777 == 0o600
    assert run(capsys, "auth", "status")[0] == 0
    run(capsys, "auth", "logout")
    code, _, err = run(capsys, "status")
    assert (code, json.loads(err)["error"]["exit_code"]) == (3, 3)


def test_wrong_code_is_not_saved(server, monkeypatch, capsys):
    monkeypatch.setattr(cli.sys, "stdin", io.StringIO("x" * 30))
    assert run(capsys, "auth", "login", "--stdin")[0] == 3
    assert not cli.SESSION.exists()


def test_code_is_never_sent_over_http(server, monkeypatch, capsys):
    monkeypatch.setenv("FPTC_API", "http://example.org")
    assert run(capsys, "status")[0] == 2


def test_status_and_docs(server, capsys):
    code, data, _ = run(capsys, "status")
    assert (code, data["rank"], data["submissions_used"]) == (0, 7, 0)
    assert run(capsys, "docs", "show", "rules")[1] == "## Rules\n\nBe **fair**\n"


def test_markdown():
    html = "<ul><li>a <code>b|c</code></li><li>d</li></ul><table><thead><tr><th>x</th></tr></thead><tbody><tr><td>1|2</td></tr></tbody></table><pre><code>p  q\nr</code></pre>"
    assert cli.markdown(html) == "- a `b|c`\n- d\n\n| x |\n|---|\n| 1\\|2 |\n\n```\np  q\nr\n```\n"


def test_kit_keeps_your_changes(entry, server, tmp_path, capsys):
    (tmp_path / "kit" / "run.py").write_text(RUN_PY + "# mine")
    assert run(capsys, "kit", "status")[1]["changed"] == ["run.py"]
    assert run(capsys, "kit", "download")[0] == 5
    assert (tmp_path / "kit" / "run.py").read_text().endswith("# mine")
    assert run(capsys, "kit", "download", "--force")[1]["overwritten"] == ["run.py"]


def test_kit_refuses_paths_outside(server, tmp_path, capsys):
    server.kit = kit_zip(**{"../../evil.py": "x"})
    assert run(capsys, "kit", "download")[0] == 1
    assert not (tmp_path / "kit").exists()


@pytest.mark.parametrize(
    ("name", "text", "problem"),
    [
        ("harness.json", '{"bad": 1}', "harness needs exactly"),
        ("REPORT.md", "template", "empty template"),
        ("REPORT.md", "", "is empty"),
        ("REPORT.md", f"code {CODE}", "personal code"),
        ("model.safetensors", "garbage", "safetensors"),
    ],
)
def test_check_finds_problems(entry, capsys, name, text, problem):
    (entry / name).write_text(text)
    code, data, _ = run(capsys, "check", "entry")
    assert code == 1
    assert problem in " ".join(data["problems"])


def test_cut_weights(entry, capsys):
    weights(entry / "model.safetensors")
    assert run(capsys, "check", "entry")[0] == 0
    weights(entry / "model.safetensors", b"\0" * 5)
    assert run(capsys, "check", "entry")[0] == 1


def test_upload_survives_failures_and_resumes(entry, server, capsys, monkeypatch):
    monkeypatch.setattr(cli, "PIECE", 10)
    path = entry / "model.safetensors"
    weights(path)
    raw = path.read_bytes()
    server.blobs[path.name] = raw[:20]
    server.files[path.name] = {"size": 10, "total": len(raw), "tag": cli.tag_of(path)}  # the server is ahead: 409
    server.fail_puts = 2
    assert run(capsys, "files", "upload", str(path))[0] == 0
    assert server.blobs[path.name] == raw
    puts = len(server.log)
    run(capsys, "files", "upload", str(path))
    assert [method for method, _ in server.log[puts:]] == ["GET", "GET"]
    assert run(capsys, "files", "remove", path.name)[1][2]["state"] == "none"


def test_nothing_is_submitted_without_consent(entry, server, capsys):
    assert run(capsys, "submissions", "create", "entry", "--dry-run")[1]["submitted"] is False
    code, _, err = run(capsys, "submissions", "create", "entry")
    assert (code, json.loads(err.splitlines()[-1])["error"]["exit_code"]) == (5, 5)
    assert not server.files
    assert not submits(server)


def test_submit_and_wait(entry, server, capsys):
    code, row, _ = run(capsys, "submissions", "create", "entry", "--yes", "--wait")
    assert (code, row["status"], row["score"], submits(server)) == (0, "scored", 41.5, 1)
    assert row["harness_sha"] == cli.sha256(entry / "harness.json")


def test_forgotten_weights_on_the_page_stop_the_submission(entry, server, capsys):
    server.files["model.safetensors"] = {"size": 1, "total": 1, "tag": "x"}
    code, data, _ = run(capsys, "submissions", "create", "entry", "--yes")
    assert (code, submits(server)) == (1, 0)
    assert "model.safetensors is on your page" in data["problems"][0]


def test_lost_answer_is_not_repeated(entry, server, capsys):
    server.lose_submit = True
    code, _, err = run(capsys, "submissions", "create", "entry", "--yes")
    assert (code, submits(server)) == (1, 1)
    assert "may have been submitted" in err


@pytest.mark.parametrize("change", [{"used": 5}, {"expired": True}])
def test_no_submissions_left(entry, server, capsys, change):
    vars(server).update(change)
    assert run(capsys, "submissions", "create", "entry", "--yes")[0] == 4


def test_wait_times_out(server, capsys):
    server.submissions.append({"status": "running", "submitted": 1.9e9, "run": 1, "of": 3})
    assert run(capsys, "submissions", "wait", "--timeout", "0")[0] == 6


def test_catalog(capsys):
    commands = {row["command"]: row for row in run(capsys, "commands")[1]["commands"]}
    assert commands["submissions create"]["side_effect"]
    assert set(cli.SIDE_EFFECTS) <= set(commands)


def test_falls_back_only_when_the_connection_fails():
    sent = []

    class Fake(httpx.BaseTransport):
        def __init__(self, name, error=None):
            self.name, self.error = name, error

        def handle_request(self, request):
            sent.append(self.name)
            if self.error:
                raise self.error("x")
            return httpx.Response(200)

    transport = cli.Transport()
    transport.any = Fake("any")
    request = httpx.Request("POST", "https://example.org")
    transport.ipv4 = Fake("ipv4", httpx.ConnectTimeout)
    assert transport.handle_request(request).status_code == 200
    transport.ipv4 = Fake("ipv4", httpx.ReadTimeout)
    with pytest.raises(httpx.ReadTimeout):
        transport.handle_request(request)
    assert sent == ["ipv4", "any", "ipv4"]


def test_bare_commands_show_help_and_flags_work_anywhere(server, capsys):
    assert "submissions" in run(capsys)[1]
    assert "upload" in run(capsys, "files")[1]
    assert run(capsys, "--json", "status")[1]["nickname"] == "tester"
    assert run(capsys, "--text", "status")[1].startswith("tester")
    assert run(capsys, "status", "--text")[1].startswith("tester")


def test_text_is_plain_in_a_pipe_and_coloured_in_a_terminal(server, capsys, monkeypatch):
    assert "\x1b" not in run(capsys, "status", "--text")[1]
    monkeypatch.setattr(cli.sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.delenv("NO_COLOR", raising=False)
    assert "\x1b" in cli.style("x", cli.BOLD)
    monkeypatch.setenv("NO_COLOR", "1")
    assert cli.style("x", cli.BOLD) == "x"
