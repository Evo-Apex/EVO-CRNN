"""验证内测直连多地址故障转移 健康地址记忆 严格证书校验与代理兼容"""

from __future__ import annotations

import http.client
import io
import socket
import ssl
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import beta_http
import beta_ota
import beta_pass
import beta_telemetry


def _fake_addrinfo(ips: list[str], family: int = socket.AF_INET):
    return [(family, socket.SOCK_STREAM, 6, "", (ip, 443)) for ip in ips]


class _FakeHTTPResponse:
    def __init__(self, status: int, body: bytes, reason: str = "OK"):
        self.status = status
        self._body = body
        self.reason = reason
        self.headers = http.client.HTTPMessage()
        self.closed = False

    def read(self, amt: int | None = None) -> bytes:
        if amt is None:
            return self._body
        return self._body[:amt]

    def close(self) -> None:
        self.closed = True


class TestBetaHttpFailover(unittest.TestCase):
    def setUp(self):
        beta_http.reset_healthy_cache()

    def tearDown(self):
        beta_http.reset_healthy_cache()

    def test_first_ip_rst_failover_and_cache_healthy_ip(self):
        """校验首地址连接重置自动切次地址成功并置顶缓存健康地址"""
        tried_ips: list[str] = []
        seen_sni: list[tuple[str, bool, int]] = []

        def _fake_conn_factory(target_ip, sni_host, port, timeout, context):
            tried_ips.append(target_ip)
            seen_sni.append((sni_host, bool(context.check_hostname), int(context.verify_mode)))

            class _Conn:
                def request(self, method, target_path, body=None, headers=None):
                    if target_ip == "104.21.57.237":
                        raise ConnectionResetError(10054, "rst")

                def getresponse(self):
                    return _FakeHTTPResponse(200, b'{"ok":true}')

                def close(self):
                    pass

            return _Conn()

        def _fake_getaddrinfo(host, port, family=0, type=0):
            if family == socket.AF_INET:
                return _fake_addrinfo(["104.21.57.237", "172.67.193.129"])
            return []

        req = urllib.request.Request("https://evo-beta.akare.space/beta/0.9.0b3/beta_pass.json", method="GET")
        with (
            mock.patch.object(urllib.request, "getproxies", return_value={}),
            mock.patch.object(socket, "getaddrinfo", side_effect=_fake_getaddrinfo),
            mock.patch.object(beta_http, "_PinnedHTTPSConnection", side_effect=_fake_conn_factory),
        ):
            with beta_http.urlopen(req, timeout=5.0, max_total_timeout=10.0) as resp:
                self.assertEqual(resp.getcode(), 200)
                self.assertEqual(resp.read(), b'{"ok":true}')
            self.assertEqual(tried_ips, ["104.21.57.237", "172.67.193.129"])
            self.assertEqual(beta_http.get_cached_healthy_ip(), "172.67.193.129")
            # 确认默认证书与主机名校验严格开启
            for sni_host, check_hostname, verify_mode in seen_sni:
                self.assertEqual(sni_host, "evo-beta.akare.space")
                self.assertTrue(check_hostname)
                self.assertEqual(verify_mode, ssl.CERT_REQUIRED)

            # 第二次请求优先命中已记忆健康地址 不再撞首地址
            tried_ips.clear()
            with beta_http.urlopen(req, timeout=5.0, max_total_timeout=10.0) as resp2:
                self.assertEqual(resp2.getcode(), 200)
            self.assertEqual(tried_ips, ["172.67.193.129"])

    def test_http_400_does_not_failover_to_next_ip(self):
        """校验四百业务状态立即抛出且绝不切换下一地址"""
        tried_ips: list[str] = []

        def _fake_conn_factory(target_ip, sni_host, port, timeout, context):
            tried_ips.append(target_ip)

            class _Conn:
                def request(self, method, target_path, body=None, headers=None):
                    pass

                def getresponse(self):
                    return _FakeHTTPResponse(400, b'{"error":"bad_payload"}', reason="Bad Request")

                def close(self):
                    pass

            return _Conn()

        def _fake_getaddrinfo(host, port, family=0, type=0):
            return _fake_addrinfo(["104.21.57.237", "172.67.193.129"]) if family == socket.AF_INET else []

        req = urllib.request.Request("https://evo-beta.akare.space/beta/0.9.0b3/telemetry", data=b"{}", method="POST")
        with (
            mock.patch.object(urllib.request, "getproxies", return_value={}),
            mock.patch.object(socket, "getaddrinfo", side_effect=_fake_getaddrinfo),
            mock.patch.object(beta_http, "_PinnedHTTPSConnection", side_effect=_fake_conn_factory),
        ):
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                beta_http.urlopen(req, timeout=6.0)
            self.assertEqual(ctx.exception.code, 400)
            ctx.exception.close()
            self.assertEqual(tried_ips, ["104.21.57.237"])

    def test_proxy_present_falls_back_to_standard_urlopen_with_single_rst_retry(self):
        """校验检测到代理时走标准打开器并在连接重置时重试一次"""
        calls: list[float] = []

        class _FakeResp:
            status = 200

            def read(self, n=-1):
                return b"proxy-ok"

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        def _fake_std_urlopen(req, timeout=0):
            calls.append(timeout)
            if len(calls) == 1:
                raise urllib.error.URLError(ConnectionResetError(10054, "proxy rst"))
            return _FakeResp()

        req = urllib.request.Request("https://evo-beta.akare.space/beta/0.9.0b3/beta_pass.json", method="GET")
        with (
            mock.patch.object(urllib.request, "getproxies", return_value={"https": "http://127.0.0.1:7890"}),
            mock.patch.object(urllib.request, "proxy_bypass", return_value=False),
            mock.patch.object(urllib.request, "urlopen", side_effect=_fake_std_urlopen),
            mock.patch.object(socket, "getaddrinfo") as mock_dns,
        ):
            with beta_http.urlopen(req, timeout=5.0) as resp:
                self.assertEqual(resp.read(), b"proxy-ok")
            self.assertEqual(calls, [5.0, 5.0])
            mock_dns.assert_not_called()

    def test_pinned_connection_uses_target_ip_and_sni_host(self):
        """校验直连连接器绑定目标地址并向默认证书上下文传入真实域名"""
        fake_sock = mock.MagicMock()
        fake_tls_sock = mock.MagicMock()
        fake_ctx = mock.MagicMock()
        fake_ctx.wrap_socket.return_value = fake_tls_sock

        conn = beta_http._PinnedHTTPSConnection("172.67.193.129", "evo-beta.akare.space", 443, 5.0, fake_ctx)
        with mock.patch.object(socket, "create_connection", return_value=fake_sock) as mock_create:
            conn.connect()
        mock_create.assert_called_once_with(("172.67.193.129", 443), 5.0)
        fake_ctx.wrap_socket.assert_called_once_with(fake_sock, server_hostname="evo-beta.akare.space")
        self.assertIs(conn.sock, fake_tls_sock)

    def test_timeout_constants_and_caller_wiring(self):
        """校验三个调用方的超时常量与默认打开器接线"""
        self.assertEqual(beta_pass.REMOTE_TIMEOUT, 5.0)
        self.assertEqual(beta_pass.REMOTE_TOTAL_TIMEOUT, 10.0)
        self.assertEqual(beta_ota.CHECKIN_TIMEOUT_S, 6.0)
        self.assertEqual(beta_ota.OTA_DOWNLOAD_TIMEOUT_S, 15.0)
        self.assertEqual(beta_telemetry.TELEMETRY_TIMEOUT_S, 6.0)

        req = urllib.request.Request("https://evo-beta.akare.space/beta/0.9.0b3/beta_pass.json", method="GET")
        with mock.patch.object(beta_http, "urlopen", return_value=io.BytesIO(b'{"payload":{}}')) as mock_open:
            data = beta_pass.fetch_remote_manifest("https://evo-beta.akare.space/beta/0.9.0b3/beta_pass.json")
            self.assertEqual(data, {"payload": {}})
            self.assertEqual(mock_open.call_count, 1)
            self.assertEqual(mock_open.call_args.kwargs["timeout"], 5.0)
            self.assertEqual(mock_open.call_args.kwargs["max_total_timeout"], 10.0)

        with mock.patch.object(beta_http, "urlopen", return_value=io.BytesIO(b"ok")) as mock_open2:
            beta_ota._default_urlopen(req, timeout=6.0)
            mock_open2.assert_called_once_with(req, timeout=6.0, max_total_timeout=6.0)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if res.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
