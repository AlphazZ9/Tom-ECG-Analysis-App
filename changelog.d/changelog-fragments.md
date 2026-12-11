### For developers
- **No more changelog conflicts between pull requests**: each pull request
  adds its own file in `changelog.d/` instead of editing `CHANGELOG.md`;
  `python -m tools.changelog --collect --version X.Y.Z` gathers them before
  a release (see `changelog.d/README.md`). `CHANGELOG.md` also merges with
  `merge=union` in git.
