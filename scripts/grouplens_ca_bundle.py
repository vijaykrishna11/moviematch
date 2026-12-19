"""Build a CA bundle that lets HTTPS verify files.grouplens.org when its server omits the
intermediate certificate (curl and Python then fail with "unable to get local issuer").

Browsers fetch the missing intermediate from the URL in the site certificate's Authority
Information Access field; this does the same, then appends it to the usual trusted roots.
Verification stays on: the intermediate is only accepted because it chains to a trusted root.

    python scripts/grouplens_ca_bundle.py /tmp/grouplens-ca.pem
    SSL_CERT_FILE=/tmp/grouplens-ca.pem python -m moviematch.cli download --config ...
"""

from __future__ import annotations

import re
import ssl
import subprocess
import sys
import urllib.request
from pathlib import Path

HOST = "files.grouplens.org"


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/grouplens-ca.pem")
    leaf = subprocess.run(
        ["openssl", "s_client", "-connect", f"{HOST}:443", "-servername", HOST],
        input="",
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    ).stdout
    pem = re.search(r"-----BEGIN CERTIFICATE-----.+?-----END CERTIFICATE-----", leaf, re.S)
    if not pem:
        raise SystemExit(f"no certificate from {HOST}")
    text = subprocess.run(
        ["openssl", "x509", "-noout", "-text"],
        input=pem.group(0),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    url = re.search(r"CA Issuers - URI:(\S+)", text)
    if not url:
        raise SystemExit("the site certificate names no issuer URL")
    with urllib.request.urlopen(url.group(1), timeout=60) as resp:  # noqa: S310 - fixed AIA URL
        der = resp.read()
    issuer = der.decode() if der.startswith(b"-----BEGIN") else ssl.DER_cert_to_PEM_cert(der)
    found = [ssl.get_default_verify_paths().cafile, "/etc/ssl/certs/ca-certificates.crt"]
    roots = next(Path(p) for p in found if p and Path(p).exists())
    out.write_text(roots.read_text() + "\n" + issuer)
    print(f"{out}: trusted roots + intermediate from {url.group(1)}")


if __name__ == "__main__":
    main()
