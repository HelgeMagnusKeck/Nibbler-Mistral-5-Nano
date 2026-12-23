# aia_tls_server.py - a helper of fetch_guard_tests.cpp (the same file in Nibbler and its Mistral 5 Nano fork): a TLS
# server whose certificate was issued by a CA that does not exist and names it by URL (AIA caIssuers and OCSP, a CRL
# distribution point), all on the test's own loopback picture server. A client whose certificate check fetches such
# URLs (Windows' chain building does unless told otherwise) asks that server; the test counts what it is asked.
# Prints "ready <port>", then one line per connection ("sni <name>", "handshake failed: ..."), and ends on a connection
# that starts with "STOP" (or after 60 s). The key is made here on each run: no key is kept in the repository.
# usage: python -I aia_tls_server.py <bind address> <logger port> <name in the certificate>
import base64
import datetime
import os
import secrets
import select
import socket
import ssl
import sys
import tempfile
import time


def der(tag, body):
    n = len(body)
    if n < 0x80:
        size = bytes([n])
    else:
        raw = n.to_bytes((n.bit_length() + 7) // 8, "big")
        size = bytes([0x80 | len(raw)]) + raw
    return bytes([tag]) + size + body


def seq(*parts):
    return der(0x30, b"".join(parts))


def uint(v):
    return der(0x02, v.to_bytes(v.bit_length() // 8 + 1, "big"))


def oid(text):
    nums = [int(x) for x in text.split(".")]
    out = bytes([40 * nums[0] + nums[1]])
    for v in nums[2:]:
        chunk = [v & 0x7F]
        v >>= 7
        while v:
            chunk.insert(0, 0x80 | (v & 0x7F))
            v >>= 7
        out += bytes(chunk)
    return der(0x06, out)


def common_name(text):
    return seq(der(0x31, seq(oid("2.5.4.3"), der(0x0C, text.encode()))))


def probable_prime(bits):
    small = [p for p in range(3, 2000, 2) if all(p % q for q in range(3, int(p ** 0.5) + 1, 2))]
    while True:
        n = secrets.randbits(bits) | (1 << (bits - 1)) | 1
        if any(n % p == 0 for p in small):
            continue
        d, r = n - 1, 0
        while d % 2 == 0:
            d, r = d // 2, r + 1
        for _ in range(20):   # Miller-Rabin
            x = pow(secrets.randbelow(n - 3) + 2, d, n)
            if x in (1, n - 1):
                continue
            for _ in range(r - 1):
                x = x * x % n
                if x == n - 1:
                    break
            else:
                break
        else:
            return n


def make_files(folder, address, logger_port, name):
    e = 65537
    while True:
        p, q = probable_prime(1024), probable_prime(1024)
        phi = (p - 1) * (q - 1)
        if p != q and phi % e:
            break
    n, d = p * q, pow(e, -1, phi)
    key = seq(uint(0), uint(n), uint(e), uint(d), uint(p), uint(q), uint(d % (p - 1)), uint(d % (q - 1)), uint(pow(q, -1, p)))
    tag = secrets.token_hex(4)
    url = "http://127.0.0.1:%d/" % logger_port
    alt = seq(der(0x82, name.encode()), der(0x87, socket.inet_aton(address)))
    aia = seq(seq(oid("1.3.6.1.5.5.7.48.2"), der(0x86, (url + "aia-%s.crt" % tag).encode())),
              seq(oid("1.3.6.1.5.5.7.48.1"), der(0x86, (url + "ocsp-%s" % tag).encode())))
    crl = seq(seq(der(0xA0, der(0xA0, der(0x86, (url + "crl-%s.crl" % tag).encode())))))
    extensions = seq(seq(oid("2.5.29.17"), der(0x04, alt)), seq(oid("1.3.6.1.5.5.7.1.1"), der(0x04, aia)),
                     seq(oid("2.5.29.31"), der(0x04, crl)))
    sha256_rsa = seq(oid("1.2.840.113549.1.1.11"), b"\x05\x00")
    now = datetime.datetime.now(datetime.timezone.utc)
    when = lambda t: der(0x17, t.strftime("%y%m%d%H%M%SZ").encode())
    public_key = seq(seq(oid("1.2.840.113549.1.1.1"), b"\x05\x00"), der(0x03, b"\x00" + seq(uint(n), uint(e))))
    to_be_signed = seq(der(0xA0, uint(2)), uint(secrets.randbits(63)), sha256_rsa, common_name("Nibbler test CA " + tag),
                       seq(when(now - datetime.timedelta(days=1)), when(now + datetime.timedelta(days=7))),
                       common_name(name), public_key, der(0xA3, extensions))
    # Signed by nobody: the issuer's key does not exist, so only its certificate (by URL) could tell.
    cert = seq(to_be_signed, sha256_rsa, der(0x03, b"\x00" + secrets.token_bytes(256)))

    def pem(kind, body):
        text = base64.b64encode(body).decode()
        lines = [text[i:i + 64] for i in range(0, len(text), 64)]
        return "-----BEGIN %s-----\n%s\n-----END %s-----\n" % (kind, "\n".join(lines), kind)

    cert_file, key_file = os.path.join(folder, "leaf.pem"), os.path.join(folder, "leaf.key")
    with open(cert_file, "w") as f:
        f.write(pem("CERTIFICATE", cert))
    with open(key_file, "w") as f:
        f.write(pem("RSA PRIVATE KEY", key))
    return cert_file, key_file


def main():
    address, logger_port, name = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    with tempfile.TemporaryDirectory() as folder:
        cert_file, key_file = make_files(folder, address, logger_port, name)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert_file, key_file)
    ctx.sni_callback = lambda sock, server_name, c: print("sni %s" % server_name, flush=True)
    listener = socket.socket()
    listener.bind((address, 0))
    listener.listen(8)
    print("ready %d" % listener.getsockname()[1], flush=True)
    end = time.monotonic() + 60
    while time.monotonic() < end:
        if not select.select([listener], [], [], 0.2)[0]:
            continue
        conn, _ = listener.accept()
        conn.settimeout(5)
        try:
            if conn.recv(4, socket.MSG_PEEK) == b"STOP":
                conn.close()
                break
            tls = ctx.wrap_socket(conn, server_side=True)
            tls.recv(4096)
            tls.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\nConnection: close\r\n\r\na picture")
            tls.close()
            print("served", flush=True)
        except (OSError, ssl.SSLError) as ex:
            print("handshake failed: %s" % ex.__class__.__name__, flush=True)
            conn.close()
    print("done", flush=True)


main()
