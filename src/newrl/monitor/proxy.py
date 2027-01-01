"""Reverse-proxy a play-attach viewer through the dashboard origin."""

from __future__ import annotations

from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler
import json
import select
import socket
from typing import Any
from urllib.parse import urlsplit

_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
}


def watch_prefix(run_id: str) -> str:
    return f"/watch/{run_id}"


def split_watch_path(path: str) -> tuple[str, str] | None:
    if not path.startswith("/watch/"):
        return None
    rest = path[len("/watch/"):]
    run_id, _, remainder = rest.partition("/")
    if not run_id:
        return None
    return run_id, "/" + remainder


def inject_watch_prefix(html: bytes, prefix: str) -> bytes:
    """Make absolute viewer requests stay under the dashboard Watch path."""
    script = (
        "<script>(()=>{"
        f"const prefix={json.dumps(prefix)};"
        "const rewrite=url=>typeof url==='string'&&url.startsWith('/')&&url!==prefix&&!url.startsWith(prefix+'/')?prefix+url:url;"
        "const fetch0=window.fetch.bind(window);"
        "window.fetch=(input,init)=>{"
        "if(typeof input==='string')input=rewrite(input);"
        "else if(input instanceof URL){const path=rewrite(input.pathname);if(path!==input.pathname)input=new URL(path+input.search,input);}"
        "else if(input instanceof Request){const u=new URL(input.url);const path=rewrite(u.pathname);if(path!==u.pathname)input=new Request(path+u.search,input);}"
        "return fetch0(input,init);};"
        "const WS=window.WebSocket;"
        "window.WebSocket=function(url,protocols){"
        "const u=new URL(url,location.href);u.pathname=rewrite(u.pathname);"
        "return protocols===undefined?new WS(u):new WS(u,protocols);};"
        "window.WebSocket.prototype=WS.prototype;"
        "Object.assign(window.WebSocket,WS);"
        "})();</script>"
    )
    text = html.decode("utf-8")
    if "<head>" in text:
        text = text.replace("<head>", "<head>" + script, 1)
    else:
        text = script + text
    return text.encode("utf-8")


def proxy_http(
    handler: BaseHTTPRequestHandler,
    backend_url: str,
    backend_path: str,
    query: str,
    *,
    prefix: str,
) -> None:
    parsed = urlsplit(backend_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    target = backend_path + (f"?{query}" if query else "")
    length = int(handler.headers.get("Content-Length", "0") or 0)
    body = handler.rfile.read(length) if length else None
    headers = {
        key: value
        for key, value in handler.headers.items()
        if key.lower() not in _HOP
    }
    headers["Host"] = f"{host}:{port}"
    if "Origin" in handler.headers:
        headers["Origin"] = f"http://{host}:{port}"
    headers["Accept-Encoding"] = "identity"
    connection = HTTPConnection(host, port, timeout=30)
    try:
        connection.request(handler.command, target, body=body, headers=headers)
        response = connection.getresponse()
        payload = response.read()
        content_type = response.getheader("Content-Type", "application/octet-stream")
        if backend_path in {"/", "/index.html"} and "html" in content_type:
            payload = inject_watch_prefix(payload, prefix)
            content_type = "text/html; charset=utf-8"
        handler.send_response(response.status)
        handler.send_header("Content-Type", content_type)
        handler.send_header("Content-Length", str(len(payload)))
        handler.send_header("Cache-Control", "no-store")
        for key, value in response.getheaders():
            if key.lower() in _HOP or key.lower() in {"content-type", "content-length", "cache-control", "content-encoding"}:
                continue
            handler.send_header(key, value)
        handler.end_headers()
        if handler.command != "HEAD":
            handler.wfile.write(payload)
    finally:
        connection.close()


def proxy_websocket(handler: BaseHTTPRequestHandler, backend_url: str, backend_path: str, query: str) -> None:
    parsed = urlsplit(backend_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    target = backend_path + (f"?{query}" if query else "")
    key = handler.headers.get("Sec-WebSocket-Key")
    if key is None:
        handler.send_error(400, "Expected a WebSocket upgrade")
        return
    upstream = socket.create_connection((host, port), timeout=10)
    try:
        request = [
            f"GET {target} HTTP/1.1",
            f"Host: {host}:{port}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key}",
            f"Sec-WebSocket-Version: {handler.headers.get('Sec-WebSocket-Version', '13')}",
            f"Origin: http://{host}:{port}",
            "",
            "",
        ]
        upstream.sendall("\r\n".join(request).encode())
        header, pending = _read_headers(upstream)
        if not header.startswith("HTTP/1.1 101") and not header.startswith("HTTP/1.0 101"):
            handler.send_error(502, "Viewer refused the WebSocket upgrade")
            return
        handler.close_connection = True
        handler.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        handler.wfile.write(header.encode() + b"\r\n\r\n")
        handler.wfile.flush()
        _splice(handler.connection, upstream, pending)
    finally:
        upstream.close()


def session_backend(session: dict[str, Any] | None, run_id: str) -> str | None:
    if session is None or session.get("run_id") != run_id or not session.get("running"):
        return None
    backend = session.get("backend_url") or session.get("url")
    if not isinstance(backend, str) or not backend.startswith("http://127.0.0.1:"):
        return None
    return backend


def _read_headers(sock: socket.socket) -> tuple[str, bytes]:
    data = b""
    while b"\r\n\r\n" not in data:
        chunk = sock.recv(4096)
        if not chunk:
            break
        data += chunk
        if len(data) > 65536:
            break
    header, _, rest = data.partition(b"\r\n\r\n")
    return header.decode("latin1"), rest


def _splice(client: socket.socket, upstream: socket.socket, pending: bytes = b"") -> None:
    if pending:
        client.sendall(pending)
    sockets = [client, upstream]
    while True:
        readable, _, failed = select.select(sockets, [], sockets, 60)
        if failed:
            return
        if not readable:
            continue
        for source in readable:
            destination = upstream if source is client else client
            try:
                chunk = source.recv(65536)
            except OSError:
                return
            if not chunk:
                return
            try:
                destination.sendall(chunk)
            except OSError:
                return
