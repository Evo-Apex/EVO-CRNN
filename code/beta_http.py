"""内测域名直连多地址故障转移与健康地址记忆客户端"""

from __future__ import annotations

import http.client
import io
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

BETA_HOST = "evo-beta.akare.space"
_HEALTHY_LOCK = threading.Lock()
_HEALTHY_IP: dict[str, str] = {}
_SSL_CTX_LOCK = threading.Lock()
_SSL_CTX: ssl.SSLContext | None = None
_NETWORK_ERRORS = (
    ConnectionResetError,
    ssl.SSLError,
    TimeoutError,
    OSError,
    http.client.HTTPException,
)


def reset_healthy_cache() -> None:
    """清空进程内健康地址缓存 供测试隔离使用"""
    with _HEALTHY_LOCK:
        _HEALTHY_IP.clear()


def get_cached_healthy_ip(host: str = BETA_HOST) -> str | None:
    """读取当前进程记忆的健康地址"""
    with _HEALTHY_LOCK:
        return _HEALTHY_IP.get(host)


def _remember_healthy_ip(host: str, ip: str) -> None:
    with _HEALTHY_LOCK:
        _HEALTHY_IP[host] = ip


def _has_active_proxy(host: str) -> bool:
    proxies = urllib.request.getproxies()
    if not proxies:
        return False
    if not (proxies.get("https") or proxies.get("all") or proxies.get("http")):
        return False
    try:
        return not urllib.request.proxy_bypass(host)
    except Exception:
        return True


def _is_reset_error(exc: BaseException) -> bool:
    if isinstance(exc, (ConnectionResetError, http.client.RemoteDisconnected)):
        return True
    if isinstance(exc, urllib.error.URLError) and not isinstance(exc, urllib.error.HTTPError):
        return isinstance(exc.reason, (ConnectionResetError, http.client.RemoteDisconnected))
    return False


def _resolve_candidate_ips(host: str, port: int) -> list[str]:
    """按 IPv4 优先解析全部去重地址 并置顶进程内健康地址"""
    ips: list[str] = []
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            infos = socket.getaddrinfo(host, port, family, socket.SOCK_STREAM)
        except OSError:
            infos = []
        for info in infos:
            ip = info[4][0]
            if ip not in ips:
                ips.append(ip)
        if ips:
            break
    healthy = get_cached_healthy_ip(host)
    if healthy and healthy in ips:
        ips.remove(healthy)
        ips.insert(0, healthy)
    return ips


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """绑定指定目标地址同时保留完整默认证书与主机名校验"""

    def __init__(self, target_ip: str, sni_host: str, port: int, timeout: float, context: ssl.SSLContext):
        super().__init__(sni_host, port=port, timeout=timeout, context=context)
        self._target_ip = target_ip
        self._sni_host = sni_host
        self._tls_ctx = context

    def connect(self) -> None:
        sock = socket.create_connection((self._target_ip, self.port), self.timeout)
        try:
            self.sock = self._tls_ctx.wrap_socket(sock, server_hostname=self._sni_host)
        except Exception:
            sock.close()
            raise


class _DirectResponse:
    """兼容标准响应接口的直连上下文包装器"""

    def __init__(self, conn: http.client.HTTPSConnection, resp: http.client.HTTPResponse):
        self._conn = conn
        self._resp = resp
        self.status = resp.status
        self.reason = resp.reason
        self.headers = resp.headers

    def getcode(self) -> int:
        return int(self.status)

    def read(self, amt: int | None = None) -> bytes:
        return self._resp.read(amt)

    def close(self) -> None:
        try:
            self._resp.close()
        finally:
            self._conn.close()

    def __enter__(self) -> "_DirectResponse":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def _get_default_ssl_context() -> ssl.SSLContext:
    """惰性缓存默认 TLS 上下文 避免每次请求重载系统根证书库"""
    global _SSL_CTX
    if _SSL_CTX is None:
        with _SSL_CTX_LOCK:
            if _SSL_CTX is None:
                _SSL_CTX = ssl.create_default_context()
    return _SSL_CTX


def _open_via_ip(
    req: urllib.request.Request,
    *,
    ip: str,
    host: str,
    port: int,
    target_path: str,
    timeout: float,
) -> _DirectResponse:
    ctx = _get_default_ssl_context()
    conn = _PinnedHTTPSConnection(ip, host, port, timeout=timeout, context=ctx)
    headers = dict(req.header_items())
    if not any(k.lower() == "host" for k in headers):
        headers["Host"] = host if port == 443 else f"{host}:{port}"
    body = req.data if isinstance(req.data, (bytes, bytearray)) else None
    try:
        conn.request(req.get_method(), target_path, body=body, headers=headers)
        resp = conn.getresponse()
    except Exception:
        conn.close()
        raise

    if resp.status < 500:
        _remember_healthy_ip(host, ip)
    if resp.status >= 400:
        err_body = b""
        try:
            err_body = resp.read(4096)
        except OSError:
            pass
        status, reason, resp_headers = resp.status, resp.reason, resp.headers
        try:
            resp.close()
        finally:
            conn.close()
        raise urllib.error.HTTPError(
            req.full_url,
            status,
            reason,
            resp_headers,
            io.BytesIO(err_body),
        )
    return _DirectResponse(conn, resp)


def urlopen(
    req: urllib.request.Request,
    *,
    timeout: float = 5.0,
    max_total_timeout: float | None = None,
):
    """兼容代理的标准打开器 直连内测域名时逐地址故障转移"""
    parsed = urllib.parse.urlsplit(req.full_url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or host != BETA_HOST:
        return urllib.request.urlopen(req, timeout=timeout)

    if _has_active_proxy(host):
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except Exception as exc:
            if _is_reset_error(exc):
                return urllib.request.urlopen(req, timeout=timeout)
            raise

    port = parsed.port or 443
    target_path = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
    ips = _resolve_candidate_ips(host, port)
    if not ips:
        return urllib.request.urlopen(req, timeout=timeout)

    deadline = (time.monotonic() + float(max_total_timeout)) if max_total_timeout is not None else None
    last_err: Exception | None = None
    for ip in ips:
        per_timeout = float(timeout)
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0.05:
                break
            per_timeout = min(per_timeout, remaining)
        try:
            return _open_via_ip(
                req,
                ip=ip,
                host=host,
                port=port,
                target_path=target_path,
                timeout=per_timeout,
            )
        except urllib.error.HTTPError:
            raise
        except _NETWORK_ERRORS as exc:
            last_err = exc
            continue
    if last_err is not None:
        if isinstance(last_err, (urllib.error.URLError, OSError)):
            raise last_err
        raise urllib.error.URLError(last_err) from last_err
    raise TimeoutError(f"beta_http timeout connecting {host}")
