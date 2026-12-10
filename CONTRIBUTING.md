# Contributing

Questions, bug reports and proposals are welcome as
[issues](https://github.com/ektrnddn/blrfit/issues).

## Reporting a problem

Please include:

- the version (`blrfit --version`) and the Python, numpy and scipy versions;
- the command or the code you ran, and its full output or traceback;
- the spectrum: a public one by its DESI TARGETID or SDSS plate, MJD and fibre, or the
  file itself if it can be shared;
- what you expected, and why.

A fit that looks wrong is easiest to check with the diagnostic figure (`<name>_fit.png`)
and the JSON summary that `blrfit fit` writes beside it.

## Proposing a change

For a change to the model or to a measurement, please open an issue first: the fits are
validated against published measurements, and a change to them needs the same checks.

```bash
git clone https://github.com/ektrnddn/blrfit.git && cd blrfit
python -m pip install -e ".[test]"
ruff check . && ruff format --check .
python -m pytest -m "not slow and not network" -n auto
```

- `tests/test_pins.py` compares fresh fits of four SDSS spectra with recorded values.
  A change under `blrfit/model/`, or to `measure.py` or `classify.py`, that moves them
  needs new pins (`tools/make_pins.py`) and a CHANGELOG entry that says what changed
  and by how much.
- The slow tests (`-m slow`) run the larger synthetic grids; run them for any change to
  the fit.
- Comments give the reason for a choice; the method and its numbers are described in
  `docs/`.

By contributing you agree that your contribution is distributed under the MIT licence
of the package.
