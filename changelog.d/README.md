# Changelog fragments

Don't edit `CHANGELOG.md` in a pull request: two pull requests open at the
same time would conflict there. Add one small file here instead, named after
the change (for example `wavelet-missed-beats.md`), written exactly as it
will read in the changelog, under one or more `### Section` headings:

```markdown
### Results
- **Wavelet (CWT) detection finds the beats it missed.** ...
```

Usual sections, in the order they appear: Results, Faster, Tools, Added,
Changed, Fixed, For developers. Mark **Results** any change that can move a
result.

`python -m tools.changelog` shows the "Unreleased" section as it will read;
before a release, `python -m tools.changelog --collect --version X.Y.Z`
writes it into `CHANGELOG.md` and deletes the fragments (commit both). A test
checks that every fragment here can be read.
