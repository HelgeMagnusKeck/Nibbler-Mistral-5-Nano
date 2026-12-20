#!/usr/bin/python3
# fake_hub.py - stands in for huggingface.co in the installer tests (install_tests.sh), on 127.0.0.1 only.
# /<org>/<repo>/resolve/<commit>/<path> answers with a redirect, as Hugging Face does, to /cdn/<org>/<repo>/<path>,
# which serves <root>/<org>/<repo>/<path> with byte ranges. Faults on request: a download cut off after some bytes,
# a server without byte ranges. Every request is written to a log, with its Range header.
#   fake_hub.py <root> <log file> <port file> [--no-ranges] [--cut <org>/<repo>/<path>:<bytes> ...]
import http.server
import os
import re
import sys
import threading
import urllib.parse

root, log_path, port_path = sys.argv[1:4]
no_ranges = '--no-ranges' in sys.argv
cuts = {}   # file -> bytes of the body to send before the connection is dropped, once
for i, a in enumerate(sys.argv):
    if a == '--cut':
        name, _, count = sys.argv[i + 1].rpartition(':')
        cuts[name] = int(count)
lock = threading.Lock()


def log(line):
    with lock, open(log_path, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *args):
        pass

    def do_HEAD(self):
        self.serve(False)

    def do_GET(self):
        self.serve(True)

    def plain(self, status, headers=()):
        self.send_response(status)
        for k, v in headers:
            self.send_header(k, v)
        self.send_header('Content-Length', '0')
        self.end_headers()

    def serve(self, with_body):
        path = urllib.parse.unquote(self.path.split('?')[0])
        asked = self.headers.get('Range') or ''
        log('%s %s range=%s' % (self.command, path, asked))
        m = re.match(r'^/([^/]+/[^/]+)/resolve/[^/]+/(.+)$', path)
        if m:
            return self.plain(302, [('Location', '/cdn/%s/%s' % (m.group(1), m.group(2)))])
        name = path[len('/cdn/'):] if path.startswith('/cdn/') else ''
        file = os.path.normpath(os.path.join(root, name))
        if not name or not file.startswith(os.path.normpath(root) + os.sep) or not os.path.isfile(file):
            return self.plain(404)
        with open(file, 'rb') as f:
            data = f.read()
        start = 0
        m = re.match(r'^bytes=(\d+)-$', asked)
        if m and not no_ranges:
            start = int(m.group(1))
            if start >= len(data):
                return self.plain(416, [('Content-Range', 'bytes */%d' % len(data))])
        body = data[start:]
        self.send_response(206 if m and not no_ranges else 200)
        self.send_header('Content-Type', 'application/octet-stream')
        self.send_header('Content-Length', str(len(body)))
        if not no_ranges:
            self.send_header('Accept-Ranges', 'bytes')
        if m and not no_ranges:
            self.send_header('Content-Range', 'bytes %d-%d/%d' % (start, len(data) - 1, len(data)))
        self.end_headers()
        if not with_body:
            return
        with lock:
            cut = cuts.pop(name, None)
        if cut is not None:   # the connection drops in the middle of the file
            self.wfile.write(body[:cut])
            self.wfile.flush()
            self.close_connection = True
            return
        self.wfile.write(body)


server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
with open(port_path + '.new', 'w', encoding='ascii') as f:
    f.write(str(server.server_address[1]))
os.replace(port_path + '.new', port_path)
server.serve_forever()
