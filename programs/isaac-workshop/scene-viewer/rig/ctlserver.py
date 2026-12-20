"""Tiny control server for the scene viewer: one WebSocket channel plus read-only HTTP for saved stills.

Standard library only, so it runs inside the Isaac Sim Python without installing anything. It lives on its own
thread with its own asyncio loop; the Kit main loop reads `inbox` and calls `broadcast()`, both thread-safe.
"""
import asyncio
import base64
import hashlib
import json
import mimetypes
import os
import queue
import struct
import threading

_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class ControlServer(threading.Thread):
    def __init__(self, port, shots_dir, host="0.0.0.0", files=None):
        super().__init__(daemon=True, name="viewer-ctl")
        self.port, self.host, self.shots_dir = port, host, shots_dir
        self.files = files or {}  # extra read-only routes: {"/thumb/": lambda name: path or None}
        self.inbox = queue.Queue()
        self._clients = {}
        self._loop = None
        self._next = 0
        self.ready = threading.Event()

    # ---- called from the Kit thread
    def broadcast(self, msg, client=None):
        if not self._loop:
            return
        data = _frame(json.dumps(msg, separators=(",", ":")).encode())
        self._loop.call_soon_threadsafe(self._write_all, data, client)

    @property
    def n_clients(self):
        return len(self._clients)

    # ---- server thread
    def run(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        srv = self._loop.run_until_complete(asyncio.start_server(self._on_conn, self.host, self.port))
        self.ready.set()
        print(f"[viewer] control channel on port {self.port}", flush=True)
        try:
            self._loop.run_until_complete(srv.serve_forever())
        except Exception:
            pass

    def _write_all(self, data, client):
        for cid, w in list(self._clients.items()):
            if client is not None and cid != client:
                continue
            try:
                w.write(data)
            except Exception:
                self._clients.pop(cid, None)

    async def _on_conn(self, reader, writer):
        try:
            head = await reader.readuntil(b"\r\n\r\n")
        except Exception:
            writer.close()
            return
        lines = head.decode("latin-1").split("\r\n")
        try:
            method, path, _ = lines[0].split(" ", 2)
        except ValueError:
            writer.close()
            return
        hdr = {}
        for ln in lines[1:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                hdr[k.strip().lower()] = v.strip()
        if hdr.get("upgrade", "").lower() == "websocket":
            await self._websocket(reader, writer, hdr)
        else:
            await self._http(writer, method, path)

    async def _http(self, writer, method, path):
        path = path.split("?", 1)[0]
        body, ctype, code = b"not found", "text/plain", "404 Not Found"
        if method == "GET" and path == "/health":
            body, ctype, code = b'{"ok":true}', "application/json", "200 OK"
        elif method == "GET" and path.startswith("/shots/"):
            name = os.path.basename(path[len("/shots/"):])
            fp = os.path.join(self.shots_dir, name)
            if name and os.path.isfile(fp):
                with open(fp, "rb") as f:
                    body = f.read()
                ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
                code = "200 OK"
        elif method == "GET":
            for prefix, lookup in self.files.items():
                if path.startswith(prefix):
                    try:
                        fp = lookup(os.path.basename(path[len(prefix):]))
                    except Exception:
                        fp = None
                    if fp and os.path.isfile(fp):
                        with open(fp, "rb") as f:
                            body = f.read()
                        ctype = mimetypes.guess_type(fp)[0] or "application/octet-stream"
                        code = "200 OK"
                    break
        writer.write(
            (
                f"HTTP/1.1 {code}\r\nContent-Type: {ctype}\r\nContent-Length: {len(body)}\r\n"
                "Access-Control-Allow-Origin: *\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n"
            ).encode()
            + body
        )
        try:
            await writer.drain()
        finally:
            writer.close()

    async def _websocket(self, reader, writer, hdr):
        key = hdr.get("sec-websocket-key", "").encode()
        acc = base64.b64encode(hashlib.sha1(key + _GUID).digest()).decode()
        writer.write(
            (
                "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {acc}\r\n\r\n"
            ).encode()
        )
        sock = writer.get_extra_info("socket")
        if sock is not None:  # control messages are tiny; never let Nagle hold them back
            import socket

            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        self._next += 1
        cid = self._next
        self._clients[cid] = writer
        self.inbox.put((cid, {"t": "_open"}))
        buf = b""
        try:
            while True:
                b0, b1 = await reader.readexactly(2)
                op, n = b0 & 0x0F, b1 & 0x7F
                if n == 126:
                    (n,) = struct.unpack(">H", await reader.readexactly(2))
                elif n == 127:
                    (n,) = struct.unpack(">Q", await reader.readexactly(8))
                mask = await reader.readexactly(4) if b1 & 0x80 else b"\0\0\0\0"
                data = bytearray(await reader.readexactly(n))
                for i in range(n):
                    data[i] ^= mask[i & 3]
                if op == 8:
                    break
                if op == 9:
                    writer.write(_frame(bytes(data), 0xA))
                    continue
                if op in (0, 1):
                    buf += bytes(data)
                    if b0 & 0x80:
                        try:
                            self.inbox.put((cid, json.loads(buf)))
                        except ValueError:
                            pass
                        buf = b""
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            pass
        finally:
            self._clients.pop(cid, None)
            self.inbox.put((cid, {"t": "_close"}))
            try:
                writer.close()
            except Exception:
                pass


def _frame(payload, op=0x1):
    n = len(payload)
    if n < 126:
        head = struct.pack(">BB", 0x80 | op, n)
    elif n < 65536:
        head = struct.pack(">BBH", 0x80 | op, 126, n)
    else:
        head = struct.pack(">BBQ", 0x80 | op, 127, n)
    return head + payload
