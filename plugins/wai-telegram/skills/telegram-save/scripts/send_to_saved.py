#!/usr/bin/env python3
"""Stream one local file to Saved Messages. Standard library only; never retries a send."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote, urlsplit


DEFAULT_ORIGIN = "https://telegram.waiwai.is"


def upload_config() -> tuple[str, str]:
    """A Mac agent may start before its login environment is configured."""
    url = os.environ.get("TELEGRAM_AI_URL", DEFAULT_ORIGIN)
    key = os.environ.get("TELEGRAM_AI_KEY")
    if key is not None or sys.platform != "darwin" or url.rstrip("/") != DEFAULT_ORIGIN:
        return url, key or ""

    def login_value(name: str) -> str:
        return subprocess.check_output(
            ["/bin/launchctl", "getenv", name],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).strip()

    # Never borrow a login key for a redirected or differently configured host.
    try:
        if login_value("TELEGRAM_AI_URL").rstrip("/") == DEFAULT_ORIGIN:
            return DEFAULT_ORIGIN, login_value("TELEGRAM_AI_KEY")
    except (OSError, subprocess.SubprocessError):
        pass
    return url, ""


def send_file(path: Path, caption: str | None = None, *, base_url: str, api_key: str) -> dict:
    parsed = urlsplit(base_url.rstrip("/"))
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("TELEGRAM_AI_URL must be an HTTP(S) server URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("TELEGRAM_AI_URL must not contain credentials, query or fragment")
    if parsed.scheme == "http" and parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("Use HTTPS for a remote Wai Telegram server")
    if not api_key:
        raise ValueError(
            "Set TELEGRAM_AI_KEY in the process environment; write permission is required"
        )
    if not path.is_file():
        raise ValueError("The selected path must be a regular file")
    if caption and len(caption.encode("utf-16-le")) // 2 > 1024:
        raise ValueError("Caption exceeds 1024 characters; send the explanation separately")

    connection_type = (
        http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    )
    connection = connection_type(parsed.hostname, parsed.port, timeout=300)
    endpoint = parsed.path.rstrip("/") + "/api/v1/messages/me/upload"
    headers = {"Authorization": "Bearer " + api_key, "Content-Type": "application/octet-stream"}
    headers["X-File-Name"] = quote(path.name, safe="")
    if caption:
        headers["X-Telegram-Caption"] = quote(caption, safe="")
    try:
        with path.open("rb") as source:
            size = os.fstat(source.fileno()).st_size
            if not size:
                raise ValueError("Cannot send an empty file")
            headers["Content-Length"] = str(size)
            connection.putrequest("POST", endpoint)
            for name, value in headers.items():
                connection.putheader(name, value)
            connection.endheaders()
            digest = hashlib.sha256()
            remaining = size
            while remaining:
                chunk = source.read(min(1024 * 1024, remaining))
                if not chunk:
                    raise RuntimeError(
                        "File changed during upload; delivery is uncertain. Do not retry automatically"
                    )
                digest.update(chunk)
                connection.send(chunk)
                remaining -= len(chunk)
            response = connection.getresponse()
            raw = response.read(65536)
        if response.status != 200:
            # Never echo raw proxy responses, credentials or request headers.
            raise RuntimeError(
                f"Wai Telegram returned HTTP {response.status}. Check access or service status; do not retry a possibly completed send automatically"
            )
        result = json.loads(raw)
        message_id = result.get("telegram_message_id")
        if result.get("chat_id") != "me" or type(message_id) is not int or message_id <= 0:
            raise RuntimeError(
                "Server did not confirm Saved Messages delivery; do not retry automatically"
            )
        if result.get("file_size") != size or result.get("sha256") != digest.hexdigest():
            raise RuntimeError(
                "Upload verification mismatch; inspect the saved file before repeating"
            )
        if result.get("saved_history_verified") is not True:
            raise RuntimeError(
                f"Telegram accepted Saved Messages #{message_id}, but history is unverified. "
                "Check that message before doing anything else. Do not resend automatically."
            )
        return result
    finally:
        connection.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--caption")
    args = parser.parse_args()
    try:
        base_url, api_key = upload_config()
        result = send_file(
            args.file.expanduser(),
            args.caption,
            base_url=base_url,
            api_key=api_key,
        )
    except (OSError, ValueError, RuntimeError, http.client.HTTPException) as error:
        if isinstance(error, (OSError, http.client.HTTPException)):
            message = "Connection interrupted; delivery is uncertain. Check Saved Messages before retrying"
        else:
            message = str(error)
        print(message, file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
