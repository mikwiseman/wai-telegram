"""Exercise the distributed uploader over real HTTP, without sending to Telegram."""

import hashlib
import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "plugins/wai-telegram/skills/telegram-save/scripts/send_to_saved.py"
)
spec = importlib.util.spec_from_file_location("send_to_saved", SCRIPT)
uploader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(uploader)


@pytest.mark.parametrize("outcome", ["success", "forbidden", "mismatch", "unverified"])
def test_uploader_streams_the_selected_file_and_never_retries(tmp_path, outcome):
    path = tmp_path / "Отчёт.bin"
    content = b"\x00\xfforiginal" * 180000
    path.write_bytes(content)
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            calls.append((self.path, dict(self.headers), data))
            self.send_response(403 if outcome == "forbidden" else 200)
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {
                        "chat_id": "me",
                        "telegram_message_id": 42,
                        "saved_history_verified": outcome != "unverified",
                        "file_size": len(data),
                        "sha256": hashlib.sha256(
                            data if outcome != "mismatch" else b"bad"
                        ).hexdigest(),
                    }
                ).encode()
            )

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        kwargs = {
            "base_url": f"http://127.0.0.1:{server.server_port}",
            "api_key": "test-key",
        }
        if outcome == "success":
            assert (
                uploader.send_file(path, "Готово 🌱", **kwargs)["telegram_message_id"]
                == 42
            )
        else:
            with pytest.raises(
                RuntimeError, match="HTTP 403|mismatch|#42.*Do not resend"
            ):
                uploader.send_file(path, "Готово 🌱", **kwargs)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert len(calls) == 1
    route, headers, data = calls[0]
    assert route == "/api/v1/messages/me/upload"
    assert data == content
    assert unquote(headers["X-File-Name"]) == path.name
    assert unquote(headers["X-Telegram-Caption"]) == "Готово 🌱"


def test_uploader_does_not_send_token_over_remote_plain_http(tmp_path):
    with pytest.raises(ValueError, match="HTTPS"):
        uploader.send_file(
            tmp_path / "file", base_url="http://example.com", api_key="test"
        )


def test_macos_uses_login_configuration_when_agent_lacks_inherited_key(monkeypatch):
    from unittest.mock import patch

    monkeypatch.delenv("TELEGRAM_AI_KEY", raising=False)
    monkeypatch.delenv("TELEGRAM_AI_URL", raising=False)
    monkeypatch.setattr(uploader.sys, "platform", "darwin")
    origin = "https://telegram.waiwai.is"
    with patch(
        "subprocess.check_output", side_effect=[origin + "\n", "login-key\n"]
    ) as get:
        assert uploader.upload_config() == (origin, "login-key")
    assert [call.args[0] for call in get.call_args_list] == [
        ["/bin/launchctl", "getenv", "TELEGRAM_AI_URL"],
        ["/bin/launchctl", "getenv", "TELEGRAM_AI_KEY"],
    ]


@pytest.mark.parametrize(
    "process_url,login_url,process_key,platform,expected",
    [
        ("https://another.example", None, None, "darwin", ""),
        (None, "https://another.example", None, "darwin", ""),
        (None, None, "key", "darwin", "key"),
        (None, None, None, "linux", ""),
        (None, None, "", "darwin", ""),
    ],
)
def test_never_mix_login_credentials_with_other_servers(
    monkeypatch, process_url, login_url, process_key, platform, expected
):
    from unittest.mock import patch

    monkeypatch.setattr(uploader.sys, "platform", platform)
    for name, value in (
        ("TELEGRAM_AI_URL", process_url),
        ("TELEGRAM_AI_KEY", process_key),
    ):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    with patch("subprocess.check_output", return_value=login_url) as get:
        assert uploader.upload_config() == (
            process_url or "https://telegram.waiwai.is",
            expected,
        )
    assert get.call_count == int(login_url is not None)
