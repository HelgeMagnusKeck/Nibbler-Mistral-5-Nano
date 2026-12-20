# installed_layout.py - nibbler.exe started from an installed layout, as on another laptop: <tmp>\bin\nibbler.exe and
# <tmp>\models\qwen4-nvfp4\ with only the tokenizer's two files (the fake engine reads nothing else). Checks that it
# finds <exe dir>\..\models without --models, that --models overrides it, the plain missing-file and missing-folder
# messages, and that without a models folder this machine's own folders are used. CPU only (--fake, no GPU):
#   <basalt>\.venv\Scripts\python.exe -I tests\server\installed_layout.py build\<name>\bin\nibbler.exe
# Prints what it checked; exit 0 when everything passed, 1 otherwise.
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

DEV_MODEL = r"<models>\RadixArk-Qwen4-35B-A3B-NVFP4"   # src/model/paths.h kDevModelDir
# Where the tokenizer's two files are copied from: the checkpoint folder NIBBLER_MODEL_DIR names, else
# NIBBLER_MODELS's qwen4-nvfp4 (the old folder is gone since 2026-12-11)
TOKENIZER_SRC = (os.environ.get("NIBBLER_MODEL_DIR")
                 or (os.path.join(os.environ["NIBBLER_MODELS"], "qwen4-nvfp4") if os.environ.get("NIBBLER_MODELS")
                     else DEV_MODEL))
# the servers started here must not find them: they test the plain layouts
os.environ.pop("NIBBLER_MODELS", None)
os.environ.pop("NIBBLER_MODEL_DIR", None)
TOKENIZER_FILES = ("tiktoken.model", "tokenizer_config.json")

failures = 0


def check(ok, what, detail=""):
    global failures
    print(("ok    " if ok else "FAIL  ") + what + ("" if ok or not detail else "\n      " + detail.replace("\n", "\n      ")))
    if not ok:
        failures += 1


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def get(port, path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def serve(exe, args, cwd):
    """Starts the server; returns (props, tokenize reply, stdout, stderr) once /health answered, or (None, ..)."""
    port = free_port()
    p = subprocess.Popen([exe, "--fake", "--port", str(port)] + args, cwd=cwd, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    props = tok = None
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and p.poll() is None:
            try:
                if get(port, "/health")[0] == 200:
                    props = get(port, "/props")[1]
                    tok = get(port, "/tokenize", {"content": "Hello, world"})[1]
                    break
            except OSError:
                time.sleep(0.1)
    finally:
        if p.poll() is None:
            p.terminate()
        out, err = p.communicate(timeout=10)
    return props, tok, out, err


def fails(exe, args, cwd):
    """Runs a start that must fail; returns (exit code, stdout, stderr)."""
    p = subprocess.run([exe, "--fake", "--port", str(free_port())] + args, cwd=cwd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=10)
    return p.returncode, p.stdout, p.stderr


def place(src_dir, dst_dir):
    """Hard links (copies on another drive) of the tokenizer's files; removing a link leaves the original alone."""
    os.makedirs(dst_dir, exist_ok=True)
    for name in TOKENIZER_FILES:
        if os.path.exists(os.path.join(dst_dir, name)):
            continue
        try:
            os.link(os.path.join(src_dir, name), os.path.join(dst_dir, name))
        except OSError:
            shutil.copyfile(os.path.join(src_dir, name), os.path.join(dst_dir, name))


def main():
    if len(sys.argv) != 2 or not os.path.isfile(sys.argv[1]):
        print("usage: installed_layout.py <path of nibbler.exe>")
        return 2
    root = tempfile.mkdtemp(prefix="nibbler-install-")
    try:
        bin_dir, models = os.path.join(root, "bin"), os.path.join(root, "models")
        os.makedirs(bin_dir)
        exe = os.path.join(bin_dir, "nibbler.exe")
        shutil.copyfile(sys.argv[1], exe)
        ckpt = os.path.join(models, "qwen4-nvfp4")
        place(TOKENIZER_SRC, ckpt)
        os.makedirs(os.path.join(models, "dflash2"))
        os.makedirs(os.path.join(models, "w4"))
        elsewhere = tempfile.gettempdir()   # the working folder must not matter
        print(f"layout: {root}\\bin\\nibbler.exe, {root}\\models\\qwen4-nvfp4\\ ({', '.join(TOKENIZER_FILES)})")

        h = subprocess.run([exe, "--help"], capture_output=True, text=True, timeout=10)
        check(h.returncode == 0 and all(f in h.stdout for f in ("--models", "--model-dir", "--drafter-dir", "--w4-file")),
              "--help exits 0 and names --models, --model-dir, --drafter-dir, --w4-file", h.stdout + h.stderr)

        # 1. no flag: <exe dir>\..\models
        props, tok, out, err = serve(exe, [], elsewhere)
        check(props is not None, "starts from the installed layout without --models, /health answers", out + err)
        if props is not None:
            check(props.get("model_path") == ckpt + " (fake engine)", f"/props model_path is {ckpt} (fake engine)",
                  f"got {props.get('model_path')!r}")
            check(bool(tok and tok.get("tokens")), "/tokenize works (tokenizer read from the models folder)", repr(tok))
        check(f"model files: {models} (next to the program)" in out, "the start line names the models folder next to "
              "the program", out)

        # 2. --models wins over the folder next to the program
        other = os.path.join(root, "other models")
        place(TOKENIZER_SRC, os.path.join(other, "qwen4-nvfp4"))
        props, _, out, err = serve(exe, ["--models", other], elsewhere)
        want = os.path.join(other, "qwen4-nvfp4") + " (fake engine)"
        check(props is not None and props.get("model_path") == want, f"--models \"{other}\" is used", out + err)

        # 3. a missing file: plain message with the file, the folder, --models and the installer
        missing = os.path.join(ckpt, "tokenizer_config.json")
        os.remove(missing)
        code, out, err = fails(exe, [], elsewhere)
        check(code == 1, "a missing tokenizer_config.json stops the start with exit code 1", f"exit {code}\n{out}{err}")
        for text, what in ((f"a model file is missing: {missing}", "the missing file"), (ckpt, "the expected folder"),
                           ("--models", "--models"), ("installer", "the installer"),
                           ("models folder next to the program", "where it looked")):
            check(text in err, f"the message names {what}", err)
        place(TOKENIZER_SRC, ckpt)

        # 4. a missing folder
        os.rename(ckpt, ckpt + ".away")
        code, out, err = fails(exe, [], elsewhere)
        check(code == 1 and f"the checkpoint folder is missing: {ckpt}" in err, "a missing qwen4-nvfp4 folder is named",
              f"exit {code}\n{err}")
        os.rename(ckpt + ".away", ckpt)

        # 5. no models folder next to the program: this machine's development folders, as before
        os.rename(models, models + ".away")
        if os.path.isdir(DEV_MODEL):
            props, _, out, err = serve(exe, [], elsewhere)
            check(props is not None and props.get("model_path") == DEV_MODEL.replace("\\", "/") + " (fake engine)",
                  "without a models folder the development folder is used", out + err)
        else:
            code, out, err = fails(exe, [], elsewhere)
            check(code == 1 and "no models folder next to the program" in err,
                  "without a models folder and without the development folder: a plain message", err)
        os.rename(models + ".away", models)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print("PASS" if failures == 0 else f"FAIL ({failures} checks)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
