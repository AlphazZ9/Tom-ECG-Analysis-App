## What changes

<!-- What the user sees change, in a few lines. -->

## Checks

- [ ] Tests pass (`python -m pytest -q`)
- [ ] User Guide / Methods updated if the behaviour changed
- [ ] Changelog: a new file in `changelog.d/` (not `CHANGELOG.md`, see
      `changelog.d/README.md`)
- [ ] For a release: the version is changed in `ecg/__init__.py`, `setup.py`,
      `packaging/ecg.spec` (and `packaging/README_BUILD.md`), in this PR or one
      already merged, and `python -m tools.changelog --collect --version X.Y.Z`
      has gathered `changelog.d/` into `CHANGELOG.md`
