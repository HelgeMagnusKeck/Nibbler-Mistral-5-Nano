<!-- Pull requests go against `development`, not `main`. The rules: CONTRIBUTING.md -->

## What and why

<!-- What does this change, and why? Link the issue: "Fixes #N" or "Refs #N". -->

## Measured

<!-- Only for changes that claim speed or touch the output. -->

- Machine (RTX Spark model / DGX Spark), memory, GPU share, driver:
- Commit before / after:
- Command or tool:
- Numbers before / after (A B B A in one session):

## Checklist

- [ ] The pull request goes against `development`, and it holds one change
- [ ] Built and tested on: [ ] Windows (`build.cmd`) [ ] Linux (`build.sh`)
- [ ] The tests in `tests/` for the parts I touched pass; output unchanged, or the change and its quality cost are described above
- [ ] New behaviour has a test (about a minute at most, exits 0 or 1)
- [ ] The component's README (and BENCHMARKS.md, if numbers changed) is updated
- [ ] No code copied from other engines; any new third-party code is MIT-compatible and listed in `third_party/README.md`
- [ ] No model files, binaries, or paths and names from my machine
- [ ] Every commit is signed off (`git commit -s`)
