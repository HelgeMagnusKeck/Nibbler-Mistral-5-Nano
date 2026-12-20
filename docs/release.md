# Release checklist

How a Nibbler release is made. Steps 1-3 run on the build machine and publish nothing. Step 4 publishes and is done
only when the owner decides to publish.

## 1. Build and package

```powershell
pwsh -File tools\release\build-release.ps1     # build\relbuild\bin\nibbler.exe: NIBBLER_RELEASE, no private strings
pwsh -File tools\release\package.ps1 -Version 0.4.8   # side file and tokenizer from NIBBLER_MODELS, else the
                                                # installed %LOCALAPPDATA%\Nibbler\models (-SideFile, -TokenizerDir)
```

`build-release.ps1` fails when the exe has no vision tower (src/vision missing from the build). `package.ps1` makes
`build\release\Nibbler-<version>-win-arm64.zip` and `build\release\SHA256SUMS` beside it, the zip's checksum for the
release page (`sha256sum -c SHA256SUMS` checks the download). It keeps the lines of other files in that folder, so the
Linux tar.gz copied there with its line from package.sh's `SHA256SUMS` stays listed; lines of files that are gone
are dropped. Inside the zip a second `SHA256SUMS` lists every file of the package. `package.json` lists the files of
`bin\`, which the installer requires. It refuses to zip when:
- the exe needs a DLL that is neither Windows' own nor in the package (dumpbin; it would take only a CUDA DLL that
  NVIDIA lets an application ship, unchanged and signed, and none is needed since 2026-12-11);
- the exe imports the Visual C++ runtime;
- the exe or a text file holds a private string;
- the side file does not match `installer\models.json`.

Linux (in WSL or on the DGX Spark):

```bash
tools/release/build-release.sh    # <build root>/relbuild/bin/nibbler: NIBBLER_RELEASE, no private strings
tools/release/package.sh          # <build root>/release/Nibbler-<version>-linux-arm64.tar.gz and SHA256SUMS
```

As on Windows, `SHA256SUMS` beside the tar.gz holds its checksum (and keeps the lines of other files in the folder),
and the one inside lists the package's files. `package.json`'s `commit` comes from git; in a work tree that Git for
Windows made (`git worktree add`, a `.git` file naming the repository by a `C:/...` path, which git under WSL cannot
follow) package.sh maps that path to `/mnt/c/...` and asks git there.

`package.sh` takes the tokenizer for its smoke test from `NIBBLER_MODEL_DIR` or `NIBBLER_MODELS`. It refuses to make
the archive when the program needs a shared library other than glibc's, `libcurl.so.4` and `libcuda.so.1`, has an
RPATH, holds a private string, or does not stop with exit code 0 on SIGTERM. `--out` must be on a Linux file system
(file modes). Add `NIBBLER_CMAKE_ARGS=-DNIBBLER_MCPU=<cores>` when the build machine's cores are not the DGX Spark's.

## 2. Test the zip

- Unpack it into a new folder and run `Install Nibbler.cmd -Source <models folder> -Link`.
- Start Nibbler from the Start Menu.
- Run `speed-test.ps1 -Quick` against it, and send one picture (`/health` says `images`).
- Uninstall.

Linux: unpack the tar.gz, run `sha256sum -c SHA256SUMS`, then `./install.sh --source <models folder> --link`,
`start-nibbler.sh --plan`, `start-nibbler.sh --service`, `stop-nibbler.sh`, `uninstall.sh`.
`bash tests/installer/linux/install_tests.sh` runs the scripts without GPU or network.

## 3. The public commit

```powershell
pwsh -File tools\release\public-commit.ps1 -Message "Nibbler <version>"
```

There is no permanent copy of the public tree on the build machine. The script works in a new folder under
`%TEMP%` and pushes nothing:
- `export.ps1` writes the tracked files of `master` with this machine's paths replaced and `tests\text\golden.bin`
  rebuilt. It fails if a private string is left; the private strings come from the machine at run time: the user
  name, git's email and its domain, LAN addresses.
- What stays private is left out: the paths of `tools\release\not-public.txt` (.gitignore syntax: research notes
  under docs/, the design records, the model descriptions in docs/spec/ and docs/nano/, the lab notes, the Nano
  engine's measurement log and lever list, `AGENTS.md`, `BENCHMARKS.md`). The copy's `.gitignore` lists them, and
  the export names every published link that pointed at one.
- A fresh clone of the public repository, on the branch `development` (`-Branch`; made from `main` when it does not
  exist yet), takes that tree over (added, changed and deleted files). `main` changes only by the owner's pull
  request from `development`.
- One commit per fix: run the script once per merged fix with `-Commit <that merge>` and a message naming it (and
  "Fixes #N" for a GitHub issue), the second and later runs with `-Clone <the public folder of the first>`, so the
  commits stack and go out with one push.
- The file modes are the commit's: Windows git (`core.filemode` false) would add every file as 100644, so the script
  sets the executable bit of each path that is 100755 in the commit (`build.sh`, `tools/gpu.sh`, the Linux
  installer's scripts) and clears it where the commit has none, with `git update-index --chmod`.
- The commit gets the author of the public repository's last commit (the owner's name with the GitHub noreply
  address); the script stops if that address is not a noreply address.

It prints the commit and the folder. `golden.bin` needs the checkpoint's tokenizer: without the models in their
development folders, give `-ModelDir <models>\qwen4-nvfp4` (an installed Nibbler has them in
`%LOCALAPPDATA%\Nibbler\models`). `export.ps1 -Out <empty folder>` alone writes only the cleaned tree.

## 4. Publish (only on the owner's decision)

- **GitHub:**
  - Run `gh auth login`; the owner does this.
  - Push the commits of step 3: `git -C <folder>\public push origin development` (the folder the script printed), and
    open (or update) the pull request development -> main that lists them. The owner merges it. The author is the
    owner's name with the GitHub noreply address, never a work address.
  - Make a pre-release from `development` (`gh release create v<version> --prerelease --target development`): testers
    find it on the release page, and neither the app's self-update nor its server update takes a pre-release. After
    the owner's merge it becomes the latest release (`gh release edit v<version> --prerelease=false --latest`).
  - The release has the zip, the tar.gz and `SHA256SUMS`: one file with a line for each archive (copy the tar.gz into
    `build\release` and add its line from package.sh's `SHA256SUMS`; a later package.ps1 run keeps it). The lists of
    the files inside each package are in the packages themselves (`sha256sum -c SHA256SUMS` after unpacking). GitHub
    also shows a sha256 digest beside each release asset (`gh release view <tag> --json assets` prints it).
  - Delete the script's folder.
- **Hugging Face:**
  - The owner creates a write token.
  - Make a model repository for the side file. It holds:
    - `dense-nvfp4.safetensors`;
    - its two manifests from the side file's folder, `dense-nvfp4.manifest.json` and `calib/corpus.manifest.json`
      (both hold relative names only);
    - the model card `installer\hf\README.md`.
  - Upload with the `hf` CLI: `hf upload <user>/<repo> <folder> .` (the token needs write access to that repository).
- **The side file is published** at `HelgeKeck/Qwen4-35B-A3B-NVFP4-Nibbler` (since 0.1.1 the installer downloads it;
  0.1.0 had it in the zip). A new side file means a new commit there, then its commit, size and sha256 in
  `installer\models.json`, then package again. `"source": "bundled"` in models.json would put a file into the zip
  instead (`package.ps1 -SideFile`).
- **Licenses:**
  - The checkpoints (`nvidia/Qwen4-35B-A3B-NVFP4`, `RadixArk/Qwen4-35B-A3B-NVFP4`) and the drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`) are
    Apache-2.0. The installer downloads them from their own repositories; they are never re-hosted.
  - `THIRD-PARTY-NOTICES.md` carries their notice.
