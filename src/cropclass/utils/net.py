"""Networking helpers: OS trust store, retrying HTTP session, parallel downloads."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

_TRUSTSTORE_INJECTED = False


def use_system_truststore() -> None:
    """Trust the operating-system certificate store in addition to ``certifi``.

    Needed behind TLS-inspecting antivirus or corporate proxies whose root
    certificate is trusted by the OS but absent from ``certifi``. On Windows a
    combined PEM bundle (certifi + Windows ROOT/CA stores) is written once and
    exported via ``SSL_CERT_FILE`` / ``REQUESTS_CA_BUNDLE`` so that every HTTP
    stack (requests, urllib3, httplib2, google-auth) verifies consistently.
    """
    global _TRUSTSTORE_INJECTED
    if _TRUSTSTORE_INJECTED:
        return
    _TRUSTSTORE_INJECTED = True
    if os.environ.get("REQUESTS_CA_BUNDLE") or sys.platform != "win32":
        return
    import ssl

    import certifi

    bundle = Path(tempfile.gettempdir()) / "cropclass-ca-bundle.pem"
    if not bundle.exists() or time.time() - bundle.stat().st_mtime > 7 * 86400:
        pems = [Path(certifi.where()).read_text(encoding="utf-8")]
        for store in ("ROOT", "CA"):
            for der, enc, _trust in ssl.enum_certificates(store):
                if enc == "x509_asn":
                    pems.append(ssl.DER_cert_to_PEM_cert(der))
        bundle.write_text("\n".join(pems), encoding="utf-8")
    for var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        os.environ[var] = str(bundle)
    try:  # httplib2 (used by earthengine-api) reads its own CA path
        import httplib2

        httplib2.CA_CERTS = str(bundle)
    except ImportError:  # pragma: no cover
        pass


def http_session(retries: int = 5, backoff: float = 0.5, pool: int = 32) -> requests.Session:
    """A ``requests`` session with exponential back-off on transient errors."""
    use_system_truststore()
    session = requests.Session()
    retry = Retry(
        total=retries,
        backoff_factor=backoff,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD"),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=pool, pool_maxsize=pool)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers["User-Agent"] = "cropclass/1.0 (research pipeline)"
    return session


def download_many(
    jobs: Iterable[tuple[str, Path]],
    workers: int = 16,
    desc: str = "download",
    skip_existing: bool = True,
) -> list[Path]:
    """Download ``(url, destination)`` pairs in parallel; returns written paths."""
    jobs = [(u, Path(p)) for u, p in jobs]
    if skip_existing:
        jobs = [(u, p) for u, p in jobs if not (p.exists() and p.stat().st_size > 0)]
    session = http_session(pool=workers)

    def _get(url: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        r = session.get(url, timeout=60)
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        tmp.write_bytes(r.content)
        tmp.replace(dest)
        return dest

    done: list[Path] = []
    if not jobs:
        return done
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_get, u, p) for u, p in jobs]
        for f in tqdm(as_completed(futures), total=len(futures), desc=desc, leave=False, disable=None):
            done.append(f.result())
    return done
