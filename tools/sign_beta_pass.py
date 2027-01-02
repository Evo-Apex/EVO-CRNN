"""离线生成并签发内测通行证 Ed25519 密钥与白名单清单"""

import argparse
import base64
import csv
import hashlib
import json
import math
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KEY_PATH = Path.home() / ".evo_beta_keys" / "evo_beta_ed25519.pem"
DEFAULT_VERSION = "0.9.0b3"
DEFAULT_DAYS = 14
DEFAULT_SALT = "evo-beta-0.9.0b3-v1"
DEFAULT_DOWNLOAD_URL = "https://evotracker.cn/#download"
BETA_HOST = "evo-beta.akare.space"
BETA_ORIGIN_PREFIX = "https://evo-beta.akare.space/beta/0.9.0b3/"
DEFAULT_PUSH_URL = "https://evo-beta.akare.space/beta/0.9.0b3/manifest"
DEFAULT_WEIGHTS_BASE_URL = "https://evo-beta.akare.space/beta/0.9.0b3/weights/"
ENV_ADMIN_TOKEN = "EVO_BETA_ADMIN_TOKEN"
ENV_SESSION_FILE = "EVO_BETA_SESSION_FILE"
MAX_OTA_BYTES_CAP = 1_048_576
EMAIL_HEADERS = {"email", "邮箱", "mail"}


def _is_inside_repo(path: Path) -> bool:
    """判断路径是否位于仓库目录内"""
    try:
        path.resolve().relative_to(REPO_ROOT.resolve())
        return True
    except ValueError:
        return False


def _utc_iso_z(dt: datetime) -> str:
    """格式化为 UTC ISO 时间串"""
    return dt.astimezone(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc_iso(value: str) -> datetime | None:
    """解析带时区的 UTC ISO 时间串"""
    if not isinstance(value, str) or not value:
        return None
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt.astimezone(timezone.utc)


def _canonical_payload_bytes(payload: dict) -> bytes:
    """序列化待签名的规范 JSON 字节"""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _validate_email(email: str) -> bool:
    """基础邮箱格式校验"""
    if not email or any(ch.isspace() for ch in email):
        return False
    if email.count("@") != 1:
        return False
    local, domain = email.split("@", 1)
    if not local or not domain or "." not in domain:
        return False
    if domain.startswith(".") or domain.endswith(".") or ".." in domain:
        return False
    return True


def _hash_email(salt: str, email: str) -> str:
    """计算加盐邮箱 SHA256 摘要"""
    return hashlib.sha256(f"{salt}:{email}".encode("utf-8")).hexdigest()


def _is_hex64(value: object) -> bool:
    """校验 64 位小写十六进制字符串"""
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _is_hex16(value: object) -> bool:
    """校验十六位小写十六进制字符串"""
    return isinstance(value, str) and len(value) == 16 and all(c in "0123456789abcdef" for c in value)


def _is_allowed_beta_url(url: object, *, subprefix: str = "") -> bool:
    """校验地址是否严格属于内测允许前缀"""
    if not isinstance(url, str) or not url:
        return False
    if any(ch.isspace() for ch in url) or "\\" in url or ".." in url:
        return False
    if not url.startswith(BETA_ORIGIN_PREFIX + subprefix):
        return False
    parsed = urllib.parse.urlsplit(url)
    return parsed.scheme == "https" and parsed.netloc == BETA_HOST


def _validate_policy(policy: dict) -> dict:
    """校验可选云控策略字典结构"""
    if not isinstance(policy, dict):
        raise ValueError("策略字段必须为对象")
    cloned = json.loads(json.dumps(policy, ensure_ascii=False))
    if "config_rev" in cloned:
        rev = cloned["config_rev"]
        if isinstance(rev, bool) or not isinstance(rev, int) or rev < 0:
            raise ValueError("策略 config_rev 必须为非负整数")
    for url_key in ("checkin_url", "telemetry_url"):
        if url_key in cloned and not _is_allowed_beta_url(cloned[url_key]):
            raise ValueError(f"策略地址超出内测允许前缀 {url_key}")
    overrides = cloned.get("tester_overrides")
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise ValueError("策略 tester_overrides 必须为对象")
        for tid, spec in overrides.items():
            if not _is_hex16(tid) or not isinstance(spec, dict):
                raise ValueError(f"策略覆写项无效 {tid}")
    weights = cloned.get("weights")
    if weights is not None:
        if not isinstance(weights, dict):
            raise ValueError("策略 weights 必须为对象")
        for kind, spec in weights.items():
            if kind not in ("crnn", "dart160") or not isinstance(spec, dict):
                raise ValueError(f"策略权重项无效 {kind}")
            if not _is_allowed_beta_url(spec.get("url"), subprefix="weights/"):
                raise ValueError(f"权重下载地址超出白名单 {kind}")
            if not _is_allowed_beta_url(spec.get("meta_url"), subprefix="weights/"):
                raise ValueError(f"权重元数据地址超出白名单 {kind}")
            if not _is_hex64(spec.get("sha256")) or not _is_hex64(spec.get("meta_sha256")):
                raise ValueError(f"权重哈希必须为六十四位小写十六进制 {kind}")
            max_bytes = spec.get("max_bytes", MAX_OTA_BYTES_CAP)
            if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0 or max_bytes > MAX_OTA_BYTES_CAP:
                raise ValueError(f"权重大小上限无效 {kind}")
    return cloned


def _origin_of(url: str) -> str:
    """提取地址的协议与主机来源"""
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme and parsed.netloc:
        return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
    return url.strip().rstrip("/").lower()


def _resolve_session_path(cli_session_file: str | None = None) -> Path:
    """解析运维登录会话文件路径"""
    if cli_session_file:
        return Path(cli_session_file)
    env_path = os.environ.get(ENV_SESSION_FILE, "").strip()
    if env_path:
        return Path(env_path)
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home())
    return base / "EvoBetaOps" / "session.json"


def _load_session(path: Path) -> dict | None:
    """读取本机运维会话 JSON"""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _parse_session_expiry(exp_raw) -> datetime | None:
    """解析会话过期时间 兼容秒级整数 纯数字串与 UTC ISO 时间串"""
    if exp_raw is None or isinstance(exp_raw, bool):
        return None
    if isinstance(exp_raw, (int, float)):
        val = float(exp_raw)
        if not math.isfinite(val):
            return None
        try:
            return datetime.fromtimestamp(val, tz=timezone.utc)
        except (OSError, OverflowError, ValueError):
            return None
    if isinstance(exp_raw, str):
        text = exp_raw.strip()
        if not text:
            return None
        if text.isdigit() or (text.count(".") == 1 and text.replace(".", "", 1).isdigit()):
            try:
                return datetime.fromtimestamp(float(text), tz=timezone.utc)
            except (OSError, OverflowError, ValueError):
                return None
        return _parse_utc_iso(text)
    return None


def _is_session_expired(session: dict, now: datetime | None = None) -> bool:
    """判断本机运维会话是否已过期"""
    exp_dt = _parse_session_expiry(session.get("expires_at"))
    if exp_dt is None:
        return False
    now_dt = now or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    return exp_dt <= now_dt


def _urlopen_beta(req: urllib.request.Request, *, timeout: float):
    """优先复用多地址故障转移打开器 不可用时回退标准打开器"""
    code_dir = str(REPO_ROOT / "code")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    try:
        import beta_http

        return beta_http.urlopen(req, timeout=timeout)
    except ImportError:
        return urllib.request.urlopen(req, timeout=timeout)


def resolve_push_token(
    cli_token: str | None = None,
    *,
    session_file: str | None = None,
    target_url: str | None = None,
) -> str | None:
    """按参数 环境变量 本机登录会话顺序解析推送令牌"""
    if cli_token:
        return cli_token.strip()
    env_val = os.environ.get(ENV_ADMIN_TOKEN, "").strip()
    if env_val:
        return env_val
    session = _load_session(_resolve_session_path(session_file))
    if not session:
        return None
    sess_token = str(session.get("access_token") or "").strip()
    if not sess_token:
        return None
    sess_origin = str(session.get("origin") or "").strip()
    if target_url and sess_origin and _origin_of(sess_origin) != _origin_of(target_url):
        return None
    if _is_session_expired(session):
        return None
    return sess_token


def push_signed_manifest(
    manifest: dict,
    *,
    url: str = DEFAULT_PUSH_URL,
    token: str,
    timeout: float = 30.0,
) -> dict:
    """推送已签名的内测清单到云端受保护接口"""
    if not _is_allowed_beta_url(url):
        raise ValueError(f"推送地址不在允许的内测前缀内 {url}")
    if not token or not str(token).strip():
        raise ValueError("缺少推送鉴权令牌")
    data = json.dumps(manifest, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": f"Evo/{DEFAULT_VERSION}",
        "Authorization": f"Bearer {str(token).strip()}",
    }
    req = urllib.request.Request(url, data=data, headers=headers, method="PUT")
    try:
        with _urlopen_beta(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace").strip()
            if not raw:
                return {"ok": True, "status": resp.status}
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {"ok": True, "status": resp.status}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"推送清单失败 状态码 {exc.code} {body}") from exc
    except (urllib.error.URLError, OSError) as exc:
        detail = getattr(exc, "reason", exc)
        raise RuntimeError(f"推送清单网络错误 {detail}") from exc


def _build_weight_entry(kind: str, onnx_path: Path) -> dict:
    """根据本地权重与元数据计算签名清单条目"""
    if kind not in ("crnn", "dart160"):
        raise ValueError(f"不支持的权重类型 {kind}")
    target = Path(onnx_path)
    if not target.is_file():
        raise FileNotFoundError(f"权重文件不存在 {target}")
    meta_path = target.with_suffix(target.suffix + ".meta.json")
    if not meta_path.is_file():
        raise FileNotFoundError(f"权重元数据文件不存在 {meta_path}")
    onnx_bytes = target.read_bytes()
    meta_bytes = meta_path.read_bytes()
    if len(onnx_bytes) > MAX_OTA_BYTES_CAP:
        raise ValueError(f"权重文件超过一兆字节上限 {target}")
    meta_obj = json.loads(meta_bytes.decode("utf-8"))
    model_id = str(meta_obj.get("release_version") or "bundled") if isinstance(meta_obj, dict) else "bundled"
    max_bytes = min(max(len(onnx_bytes) + 4096, 131072), MAX_OTA_BYTES_CAP)
    return {
        "id": model_id,
        "url": f"{DEFAULT_WEIGHTS_BASE_URL}{target.name}",
        "sha256": hashlib.sha256(onnx_bytes).hexdigest(),
        "meta_url": f"{DEFAULT_WEIGHTS_BASE_URL}{meta_path.name}",
        "meta_sha256": hashlib.sha256(meta_bytes).hexdigest(),
        "max_bytes": max_bytes,
    }


def _resolve_override_tid(ident_raw: str, salt: str) -> str:
    """将邮箱或十六位匿名标识统一解析为十六位测试者编号"""
    ident = ident_raw.strip().lower()
    if "@" in ident:
        if not _validate_email(ident):
            raise ValueError(f"覆写邮箱格式无效 {ident}")
        return _hash_email(salt, ident)[:16]
    if not _is_hex16(ident):
        raise ValueError(f"覆写标识必须为邮箱或十六位十六进制 {ident}")
    return ident


def _merge_tester_override(policy: dict, tid: str, ov_obj: dict) -> None:
    """合并单人覆写字典并深度合并灰度权重子字典"""
    overrides = policy.setdefault("tester_overrides", {})
    existing = overrides.get(tid)
    if isinstance(existing, dict):
        merged = dict(existing)
        for k, v in ov_obj.items():
            if k == "weights" and isinstance(v, dict) and isinstance(merged.get("weights"), dict):
                w_merged = dict(merged["weights"])
                w_merged.update(v)
                merged["weights"] = w_merged
            else:
                merged[k] = v
        overrides[tid] = merged
    else:
        overrides[tid] = dict(ov_obj)


def _apply_override(policy: dict, spec: str, salt: str) -> None:
    """解析单人覆写参数并写入策略字典"""
    if "=" not in spec:
        raise ValueError(f"覆写参数缺少等号 {spec}")
    left, right = spec.split("=", 1)
    tid = _resolve_override_tid(left, salt)
    rhs = right.strip()
    if rhs.startswith("{"):
        ov_obj = json.loads(rhs)
        if not isinstance(ov_obj, dict):
            raise ValueError("覆写 JSON 必须为对象")
    else:
        ov_obj = {"mode": rhs}
    _merge_tester_override(policy, tid, ov_obj)


def _apply_override_json(policy: dict, spec: str, salt: str) -> None:
    """解析单人 JSON 文本或文件覆写参数并合并到策略字典"""
    if "=" not in spec:
        raise ValueError(f"覆写 JSON 参数缺少等号 {spec}")
    left, right = spec.split("=", 1)
    tid = _resolve_override_tid(left, salt)
    rhs = right.strip()
    candidate = Path(rhs)
    raw_text = candidate.read_text(encoding="utf-8") if (not rhs.startswith("{") and candidate.is_file()) else rhs
    ov_obj = json.loads(raw_text)
    if not isinstance(ov_obj, dict):
        raise ValueError("覆写 JSON 内容必须为对象")
    _merge_tester_override(policy, tid, ov_obj)


def _apply_canary_weight(policy: dict, ident_raw: str, wspec: str, salt: str) -> None:
    """解析单人灰度权重并写入对应测试者覆写表"""
    if "=" not in wspec:
        raise ValueError(f"灰度权重参数缺少等号 {wspec}")
    tid = _resolve_override_tid(ident_raw, salt)
    kind_raw, target_raw = wspec.split("=", 1)
    kind = kind_raw.strip()
    if kind not in ("crnn", "dart160"):
        raise ValueError(f"不支持的灰度权重类型 {kind}")
    target = target_raw.strip()
    if target.lower() == "null":
        entry: dict | str | None = None
    elif target.lower() == "bundled":
        entry = "bundled"
    else:
        entry = _build_weight_entry(kind, Path(target))
    _merge_tester_override(policy, tid, {"weights": {kind: entry}})


def generate_keypair_files(out_path, *, force: bool = False, allow_repo_path: bool = False) -> dict:
    """生成 Ed25519 私钥文件并返回公钥 Base64 与指纹"""
    target = Path(out_path)
    if not allow_repo_path and _is_inside_repo(target):
        raise ValueError("拒绝把私钥写入仓库目录内 请使用仓库外路径或显式传入 allow repo path 参数")
    if target.exists() and not force:
        raise FileExistsError(f"私钥文件已存在 {target}")
    private_key = Ed25519PrivateKey.generate()
    pem_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(pem_bytes)
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass
    pub_raw = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return {
        "private_key_path": str(target),
        "public_key_b64": base64.b64encode(pub_raw).decode("ascii"),
        "fingerprint": hashlib.sha256(pub_raw).hexdigest(),
    }


def load_emails(path) -> list[str]:
    """从 txt 或 csv 文件读取并校验归一化邮箱列表"""
    source = Path(path)
    text = source.read_text(encoding="utf-8-sig")
    emails: list[str] = []
    if source.suffix.lower() == ".csv":
        reader = csv.reader(text.splitlines())
        col_idx: int | None = None
        for line_no, row in enumerate(reader, start=1):
            if not row or all(not cell.strip() for cell in row):
                continue
            first = row[0].strip()
            if first.startswith("#"):
                continue
            if col_idx is None:
                detected = None
                for idx, cell in enumerate(row):
                    if cell.strip().lower() in EMAIL_HEADERS:
                        detected = idx
                        break
                if detected is not None:
                    col_idx = detected
                    continue
                col_idx = 0
                if first.lower() in {"email", "邮箱"}:
                    continue
            if col_idx >= len(row):
                raise ValueError(f"第 {line_no} 行缺少邮箱列")
            email = row[col_idx].strip().lower()
            if not _validate_email(email):
                raise ValueError(f"第 {line_no} 行邮箱格式无效 {email}")
            emails.append(email)
    else:
        for line_no, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            email = stripped.lower()
            if not _validate_email(email):
                raise ValueError(f"第 {line_no} 行邮箱格式无效 {email}")
            emails.append(email)
    result = sorted(set(emails))
    if not result:
        raise ValueError("白名单邮箱列表为空")
    return result


def build_signed_manifest(
    private_key_path,
    emails: list[str],
    *,
    version: str = DEFAULT_VERSION,
    issuer: str,
    days: int = DEFAULT_DAYS,
    salt: str = DEFAULT_SALT,
    download_url: str = DEFAULT_DOWNLOAD_URL,
    issued_at: datetime | None = None,
    policy: dict | None = None,
) -> dict:
    """使用私钥构建并自检已签名的内测清单"""
    if not version or not isinstance(version, str):
        raise ValueError("版本号不能为空")
    if not issuer or not isinstance(issuer, str) or not issuer.strip():
        raise ValueError("签发者不能为空")
    if isinstance(days, bool) or not isinstance(days, int) or days < 1:
        raise ValueError("有效天数必须为大于等于 1 的整数")
    if not salt or not isinstance(salt, str):
        raise ValueError("盐值不能为空")
    if not isinstance(download_url, str) or not download_url.startswith("https://"):
        raise ValueError("下载地址必须以 https 开头")
    normalized = sorted({str(e or "").strip().lower() for e in emails})
    if not normalized or any(not _validate_email(e) for e in normalized):
        raise ValueError("邮箱列表为空或包含无效邮箱")

    pem_bytes = Path(private_key_path).read_bytes()
    private_key = serialization.load_pem_private_key(pem_bytes, password=None)
    if not isinstance(private_key, Ed25519PrivateKey):
        raise ValueError("私钥不是 Ed25519 格式")

    issued_dt = (issued_at or datetime.now(timezone.utc)).astimezone(timezone.utc).replace(microsecond=0)
    expires_dt = issued_dt + timedelta(days=days)
    hashes = sorted({_hash_email(salt, e) for e in normalized})
    payload = {
        "schema": 1,
        "version": version,
        "issuer": issuer.strip(),
        "issued_at": _utc_iso_z(issued_dt),
        "expires_at": _utc_iso_z(expires_dt),
        "grace_days": min(days, 14),
        "salt": salt,
        "download_url": download_url,
        "hashes": hashes,
    }
    if policy is not None:
        payload["policy"] = _validate_policy(policy)
    canonical = _canonical_payload_bytes(payload)
    sig_bytes = private_key.sign(canonical)
    signature = base64.b64encode(sig_bytes).decode("ascii")
    manifest = {"payload": payload, "signature": signature}

    serialized_lower = json.dumps(manifest, ensure_ascii=False, indent=2).lower()
    for email in normalized:
        if email in serialized_lower:
            raise ValueError("自检失败 序列化结果中包含明文邮箱")
    private_key.public_key().verify(base64.b64decode(signature, validate=True), canonical)
    return manifest


def verify_manifest_file(
    manifest_path,
    pubkey_b64: str,
    *,
    expected_version: str = DEFAULT_VERSION,
    check_email: str | None = None,
) -> tuple[bool, str]:
    """校验已签名的内测清单文件 并可选核对指定邮箱"""
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return False, "清单格式不是 JSON 对象"
    payload = raw.get("payload")
    signature = raw.get("signature")
    if not isinstance(payload, dict) or not isinstance(signature, str):
        return False, "清单缺少 payload 或 signature 字段"
    try:
        pub_bytes = base64.b64decode(pubkey_b64, validate=True)
        sig_bytes = base64.b64decode(signature, validate=True)
    except ValueError:
        return False, "公钥或签名 Base64 解码失败"
    if len(pub_bytes) != 32 or len(sig_bytes) != 64:
        return False, "公钥或签名长度无效"
    try:
        Ed25519PublicKey.from_public_bytes(pub_bytes).verify(sig_bytes, _canonical_payload_bytes(payload))
    except (InvalidSignature, ValueError):
        return False, "Ed25519 签名校验失败"

    if payload.get("schema") != 1 or isinstance(payload.get("schema"), bool):
        return False, "清单 schema 不受支持"
    if payload.get("version") != expected_version:
        return False, f"清单版本不匹配 期望 {expected_version} 实际 {payload.get('version')}"
    salt = payload.get("salt")
    issuer = payload.get("issuer")
    hashes = payload.get("hashes")
    if not isinstance(salt, str) or not salt or not isinstance(issuer, str) or not issuer:
        return False, "清单 salt 或 issuer 无效"
    if not isinstance(hashes, list) or not hashes or not all(_is_hex64(h) for h in hashes):
        return False, "清单 hashes 无效"
    issued_dt = _parse_utc_iso(payload.get("issued_at"))
    expires_dt = _parse_utc_iso(payload.get("expires_at"))
    if issued_dt is None or expires_dt is None or expires_dt <= issued_dt:
        return False, "清单时间字段无效"
    if datetime.now(timezone.utc) > expires_dt:
        return False, f"清单已过期 过期时间 {payload.get('expires_at')}"

    summary = f"校验通过 版本 {payload['version']} 签发者 {issuer} 条数 {len(hashes)} 过期 {payload['expires_at']}"
    if check_email is not None:
        normalized = str(check_email).strip().lower()
        found = _hash_email(salt, normalized) in set(hashes)
        status = "在白名单内" if found else "不在白名单内"
        summary = f"{summary} 邮箱检查 {status}"
    return True, summary


def _build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器"""
    parser = argparse.ArgumentParser(description="离线签发与校验 Evo 内测通行证")
    sub = parser.add_subparsers(dest="command", required=True)

    p_key = sub.add_parser("keygen", help="生成 Ed25519 密钥对")
    p_key.add_argument("--out", default=str(DEFAULT_KEY_PATH))
    p_key.add_argument("--force", action="store_true")
    p_key.add_argument("--allow-repo-path", action="store_true")

    p_sign = sub.add_parser("sign", help="签发内测白名单清单")
    p_sign.add_argument("--key", required=True)
    p_sign.add_argument("--emails", required=True)
    p_sign.add_argument("--version", default=DEFAULT_VERSION)
    p_sign.add_argument("--issuer", required=True)
    p_sign.add_argument("--days", type=int, default=DEFAULT_DAYS)
    p_sign.add_argument("--salt", default=DEFAULT_SALT)
    p_sign.add_argument("--download-url", default=DEFAULT_DOWNLOAD_URL)
    p_sign.add_argument("--out", default="beta_pass.json")
    p_sign.add_argument("--policy", default=None)
    p_sign.add_argument("--set-rev", type=int, default=None)
    p_sign.add_argument("--override", action="append", default=[])
    p_sign.add_argument("--override-json", action="append", default=[])
    p_sign.add_argument("--canary-weight", nargs=2, action="append", default=[])
    p_sign.add_argument("--weight", action="append", default=[])
    p_sign.add_argument("--push", action="store_true")
    p_sign.add_argument("--push-url", default=DEFAULT_PUSH_URL)
    p_sign.add_argument("--session-file", default=None)
    p_sign.add_argument("--token", default=None)

    p_verify = sub.add_parser("verify", help="校验已签发清单")
    p_verify.add_argument("--manifest", required=True)
    p_verify.add_argument("--pubkey", required=True)
    p_verify.add_argument("--version", default=DEFAULT_VERSION)
    p_verify.add_argument("--check-email", default=None)
    return parser


def main(argv=None) -> int:
    """命令行入口"""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "keygen":
            info = generate_keypair_files(args.out, force=args.force, allow_repo_path=args.allow_repo_path)
            print(f"私钥已保存 {info['private_key_path']}")
            print(f"BETA_PUBLIC_KEY_B64={info['public_key_b64']}")
            print(f"公钥 SHA256 指纹 {info['fingerprint']}")
            print("警告 请妥善离线保管私钥 切勿提交到仓库")
            return 0
        if args.command == "sign":
            emails = load_emails(args.emails)
            policy: dict | None = None
            if args.policy:
                loaded_policy = json.loads(Path(args.policy).read_text(encoding="utf-8"))
                if not isinstance(loaded_policy, dict):
                    raise ValueError("策略文件必须为 JSON 对象")
                policy = loaded_policy
            if args.set_rev is not None or args.override or args.override_json or args.canary_weight or args.weight:
                if policy is None:
                    policy = {}
            if args.set_rev is not None:
                policy["config_rev"] = args.set_rev
            for spec in args.override:
                _apply_override(policy, spec, args.salt)
            for jspec in args.override_json:
                _apply_override_json(policy, jspec, args.salt)
            for ident_raw, cwspec in args.canary_weight:
                _apply_canary_weight(policy, ident_raw, cwspec, args.salt)
            for wspec in args.weight:
                if "=" not in wspec:
                    raise ValueError(f"权重参数缺少等号 {wspec}")
                kind, wpath = wspec.split("=", 1)
                entry = _build_weight_entry(kind.strip(), Path(wpath.strip()))
                policy.setdefault("weights", {})[kind.strip()] = entry
            manifest = build_signed_manifest(
                args.key,
                emails,
                version=args.version,
                issuer=args.issuer,
                days=args.days,
                salt=args.salt,
                download_url=args.download_url,
                policy=policy,
            )
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"签发完成 输出 {out_path} 哈希条数 {len(manifest['payload']['hashes'])}")
            if args.push:
                tok = resolve_push_token(args.token, session_file=args.session_file, target_url=args.push_url)
                if not tok:
                    raise ValueError("未找到可用的推送鉴权令牌 请先登录运维会话或传入 token 参数")
                res = push_signed_manifest(manifest, url=args.push_url, token=tok)
                print(f"推送完成 地址 {args.push_url} 结果 {res}")
            return 0
        if args.command == "verify":
            ok, message = verify_manifest_file(
                args.manifest,
                args.pubkey,
                expected_version=args.version,
                check_email=args.check_email,
            )
            print(message)
            return 0 if ok else 1
    except Exception as exc:
        print(f"执行失败 {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
