"""Who may use the HTTP server, and what one connection can cost it."""
from __future__ import annotations

import contextlib
import http.client
import json
import os
import socket
import threading
import time
import unittest
from unittest.mock import patch

from flyweight import server as server_module
from flyweight.server import (
    FlyweightHTTPServer, InferenceService, _header_host, _host_allowed, _origin_allowed,
    create_handler,
)
from flyweight.vision import ImageInput
from tests.test_server import StubGenerator


class Reply:
    def __init__(self, raw: bytes) -> None:
        head, _, self.body = raw.partition(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        self.status = int(lines[0].split()[1]) if lines[0] else 0
        self.headers = {name.lower(): value for name, _, value in
                        (line.partition(": ") for line in lines[1:])}


class ServerCase(unittest.TestCase):
    def start(self, **options: object) -> int:
        server = FlyweightHTTPServer(
            ("127.0.0.1", 0),
            create_handler(InferenceService("m", StubGenerator(), **options)),  # type: ignore[arg-type]
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server.server_port

    def raw(self, port: int, data: bytes, wait: float = 3.0) -> bytes:
        """Everything the server sends until it closes the connection."""
        out = b""
        with socket.create_connection(("127.0.0.1", port), timeout=wait) as connection:
            connection.sendall(data)
            with contextlib.suppress(TimeoutError, ConnectionError):
                while chunk := connection.recv(65536):
                    out += chunk
        return out

    def ask(self, port: int, method: str = "GET", path: str = "/v1/models",
            **headers: str) -> Reply:
        named = {"Host": f"127.0.0.1:{port}", "Connection": "close",
                 **{name.replace("_", "-"): value for name, value in headers.items()}}
        lines = "".join(f"{name}: {value}\r\n" for name, value in named.items() if value)
        return Reply(self.raw(port, f"{method} {path} HTTP/1.1\r\n{lines}\r\n".encode()))


class OriginTests(ServerCase):
    def test_which_origins_are_allowed(self) -> None:
        for origin in ("http://127.0.0.1:8000", "http://localhost:3000", "http://[::1]:5173",
                       "https://chat.localhost", "app://obsidian.md", "vscode-webview://x",
                       "http://192.168.1.5:8000"):
            self.assertTrue(_origin_allowed(origin, "192.168.1.5:8000", None), origin)
        for origin in ("https://site.example", "null", "", "http://192.168.1.5:9000", "file://",
                       "http://localhost.site.example", "http://127.0.0.1.site.example",
                       "http://localhost@site.example", "http://[bad"):
            self.assertFalse(_origin_allowed(origin, "192.168.1.5:8000", None), origin)
        self.assertTrue(_origin_allowed("https://App.example", "h", "https://app.example/"))
        self.assertFalse(_origin_allowed("https://other.example", "h", "https://app.example"))
        self.assertTrue(_origin_allowed("null", "h", "*"))

    def test_which_names_a_loopback_server_answers_to(self) -> None:
        for host in ("", "localhost:8000", "127.0.0.1", "[::1]:8000", "192.168.1.5", "pc.local",
                     "host.docker.internal:8000", socket.gethostname(), "app.example"):
            self.assertTrue(_host_allowed(host, "127.0.0.1", "https://app.example"), host)
        for host in ("site.example", "127.0.0.1.site.example", "[bad", "local"):
            self.assertFalse(_host_allowed(host, "127.0.0.1", None), host)
        self.assertEqual(_header_host("LocalHost.:80"), "localhost")

    def test_an_unknown_page_is_refused(self) -> None:
        port = self.start()
        for method, path in (("GET", "/v1/models"), ("OPTIONS", "/v1/chat/completions"),
                             ("POST", "/v1/chat/completions"), ("DELETE", "/v1/responses/x"),
                             ("GET", "/health"), ("HEAD", "/health")):
            reply = self.ask(port, method, path, Origin="https://site.example")
            self.assertEqual(reply.status, 403, (method, path))
            self.assertNotIn("access-control-allow-origin", reply.headers)
        self.assertEqual(self.ask(port, Host="site.example").status, 403)

    def test_known_callers_are_answered(self) -> None:
        port = self.start()
        self.assertEqual(self.ask(port).status, 200)
        self.assertNotIn("access-control-allow-origin", self.ask(port).headers)
        for origin in ("http://localhost:3000", f"http://127.0.0.1:{port}"):
            for method, status in (("GET", 200), ("OPTIONS", 204)):
                reply = self.ask(port, method, Origin=origin)
                self.assertEqual(reply.status, status)
                self.assertEqual(reply.headers["access-control-allow-origin"], origin)
                self.assertEqual(reply.headers["vary"], "Origin")

    def test_cors_origin_opens_the_server_to_a_page(self) -> None:
        port = self.start(cors_origin="https://app.example")
        reply = self.ask(port, Origin="https://app.example", Host="app.example")
        self.assertEqual((reply.status, reply.headers["access-control-allow-origin"]),
                         (200, "https://app.example"))
        self.assertEqual(self.ask(port, Origin="https://site.example").status, 403)
        port = self.start(cors_origin="*")
        reply = self.ask(port, Origin="https://site.example", Host="site.example")
        self.assertEqual((reply.status, reply.headers["access-control-allow-origin"]), (200, "*"))

    def test_a_key_makes_the_name_irrelevant(self) -> None:
        port = self.start(api_key="k")
        self.assertEqual(self.ask(port, Host="proxy.example").status, 401)
        self.assertEqual(self.ask(port, Host="proxy.example", x_api_key="k").status, 200)


class KeyTests(ServerCase):
    def test_a_key_outside_ascii(self) -> None:
        port = self.start(api_key="ключ")
        for sent, status in (("ключ", 200), ("клю", 401), ("k", 401)):
            self.assertEqual(self.ask(port, Authorization=f"Bearer {sent}").status, status)
            self.assertEqual(self.ask(port, x_api_key=sent).status, status)
        self.assertEqual(self.ask(self.start(api_key="k"), x_api_key="ключ").status, 401)


class ConnectionTests(ServerCase):
    def test_an_unread_body_is_not_taken_for_a_request(self) -> None:
        inner = b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nx-api-key: k\r\n\r\n"
        head = (b"Host: localhost\r\nContent-Type: application/json\r\n"
                b"Content-Length: %d\r\n" % len(inner))
        port = self.start(api_key="k")
        for start in (b"POST /v1/chat/completions HTTP/1.1\r\n",
                      b"GET /v1/models HTTP/1.1\r\nx-api-key: k\r\n",
                      b"DELETE /v1/responses/x HTTP/1.1\r\nx-api-key: k\r\n",
                      b"GET /favicon.svg HTTP/1.1\r\n"):
            answer = self.raw(port, start + head + b"\r\n" + inner)
            self.assertEqual(answer.count(b"HTTP/1.1 "), 1, start)
            self.assertIn(b"Connection: close", answer)

    def test_a_connection_whose_body_was_read_stays_open(self) -> None:
        body = b'{"content": "hi"}'
        request = (b"POST /tokenize HTTP/1.1\r\nHost: localhost\r\n"
                   b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body)) + body
        answer = self.raw(self.start(), request * 2, wait=1.0)
        self.assertEqual(answer.count(b"HTTP/1.1 "), 2)
        self.assertNotIn(b"Connection: close", answer)

    def test_a_body_without_one_clear_length_is_refused(self) -> None:
        port = self.start()
        for headers, status in (("Transfer-Encoding: chunked\r\n", 411),
                                ("Transfer-Encoding: chunked\r\nContent-Length: 2\r\n", 411),
                                ("Content-Length: 2\r\nContent-Length: 3\r\n", 400),
                                ("Content-Length: +2\r\n", 400), ("Content-Length: 1_0\r\n", 400),
                                ("Content-Length: -1\r\n", 400), ("Content-Length: x\r\n", 400)):
            answer = self.raw(port, (
                "POST /tokenize HTTP/1.1\r\nHost: localhost\r\n"
                f"Content-Type: application/json\r\n{headers}\r\n{{}}").encode())
            self.assertEqual(Reply(answer).status, status, headers)
            self.assertEqual(answer.count(b"HTTP/1.1 "), 1, headers)

    def test_only_a_served_connection_may_idle(self) -> None:
        port = self.start(request_timeout_seconds=0.4, keepalive_timeout_seconds=30.0)
        started = time.monotonic()
        self.assertEqual(self.raw(port, b"", wait=5.0), b"")
        self.assertLess(time.monotonic() - started, 4.0)
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        self.addCleanup(connection.close)
        connection.connect()
        first = connection.sock
        for _ in range(2):
            connection.request("GET", "/health")
            connection.getresponse().read()
            self.assertIs(connection.sock, first)
            time.sleep(0.9)

    @unittest.skipUnless(os.name == "nt", "Windows lets programs share a port")
    def test_no_other_program_can_listen_on_the_port(self) -> None:
        port = self.start()
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as other:
            other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            with self.assertRaises(OSError):
                other.bind(("127.0.0.1", port))

    def test_a_stopped_server_leaves_its_port_usable(self) -> None:
        handler = create_handler(InferenceService("m", StubGenerator()))
        port = 0
        for _ in range(3):
            server = FlyweightHTTPServer(("127.0.0.1", port), handler)
            port = server.server_port
            threading.Thread(target=server.serve_forever, daemon=True).start()
            # The server closes first, which leaves its side in TIME_WAIT.
            self.assertEqual(self.ask(port, "GET", "/health").status, 200)
            server.shutdown()
            server.server_close()


class StoredResponseTests(unittest.TestCase):
    def test_the_store_is_bounded_by_memory(self) -> None:
        service = InferenceService("m", StubGenerator(), context_window=1 << 20)

        def ask(text: str) -> str:
            return str(service.response({"model": "m", "input": text})["id"])

        with patch.object(server_module, "MAX_STORED_RESPONSE_BYTES", 60_000):
            ids = [ask("x" * 20_000) for _ in range(5)]
            self.assertLess(len(service._response_records), 5)
            self.assertIn(ids[-1], service._response_records)
            self.assertNotIn(ids[0], service._response_records)
            last = ask("x" * 200_000)  # too large on its own, but the newest is kept
        self.assertEqual(list(service._response_records), [last])
        self.assertEqual(set(service._response_sizes), {last})
        service.delete_response(last)
        self.assertEqual(service._response_sizes, {})

    def test_pictures_count(self) -> None:
        self.assertGreater(server_module._held_bytes([{"images": [ImageInput.of(b"x" * 5000)]}]), 5000)


class ImagePolicyTests(unittest.TestCase):
    def test_every_engine_follows_the_policy_it_was_given(self) -> None:
        class Service(InferenceService):
            def __init__(self, image_urls: str) -> None:
                # As the engines' services do: set, then the shared constructor.
                self.image_urls = image_urls
                super().__init__("m", StubGenerator())

        payload = json.loads("""{"model": "m", "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "http://127.0.0.1:9/a.png"}}]}]}""")
        for policy, note in (("deny", "disabled"), ("public", "private addresses")):
            service = Service(policy)
            self.assertEqual(service.image_urls, policy)
            with patch.object(server_module, "_chat_messages",
                              wraps=server_module._chat_messages) as parsed:
                service.chat_completion(payload)
            self.assertEqual(parsed.call_args.kwargs["remote_images"], policy)
            messages, _ = server_module._chat_messages(payload, remote_images=policy)
            self.assertIn(note, messages[-1]["content"])


if __name__ == "__main__":
    unittest.main()
