# Changelog

The full notes of versions up to 0.2.0 are attached to the v0.3.0rc1 pre-release on GitHub,
and each version is preserved by its tag.

## 0.6.0 (unreleased)

The version of the fits of Dadiani & Palmese (2026): the Hβ complex gains a broad [O III] base, its [O III] core
starts on a match of the doublet, and the Hα virial mass follows Reines et al. (2013). The deprecated `blrfit.rv`
and candidate tiers are removed, and the package is published on PyPI.

### Fits and masses

- The Hα virial mass (`physics.virial_mass_halpha`, and with it `target_mass` and the multi-epoch `--masses`)
  follows Reines et al. (2013, eq. 5, as given by Reines & Volonteri 2015, eq. 1) instead of Greene & Ho (2005):
  higher by 0.30 − 0.08 log(L_Hα / 10⁴² erg s⁻¹) dex, +0.30 dex in the median of the DESI DR2 Hα tier, so the
  Hα and Hβ (Vestergaard & Peterson 2006) masses now agree to 0.05 dex where both exist (they were 0.30 dex
  apart). It is also the calibration of the black hole–host relation of Reines & Volonteri (2015). The Roche
  ceiling v_max grows and P_min shortens by 10^(±Δ/2). The fits and the Greene & Ho luminosity relations used
  for a `pl_unphysical` continuum are unchanged.
- The [O III] core of the Hβ complex starts where both [O III] lines best match the data (a matched filter of
  the doublet, weighted by the inverse variance and insensitive to a flat pedestal; `O3_START_MATCH_*`), not
  at the highest point of the data smoothed over three pixels. A single sky residual near the observed [O III]
  outranked a weak line in that search; the core started on the residual and stayed there, raised by the
  amplitude ordering to the height of the wing, which fitted the line, and the systemic velocity was that of
  the residual, 1000–1400 km/s off. On the DESI DR2 Hβ tier half of the strong offsets in a random sample of
  5,000 fits had the wing more than 700 km/s from the core; of the 130 Hβ gold candidates, 44 of the 50 such
  fits move their systemic velocity onto the [O III] line and lose the offset.
- New Hβ columns where the [O III] core sets the systemic velocity: `o3_match_snr` (S/N of the doublet match),
  `o3_wing_dv` (wing velocity from the core) and `tags`, with `o3_weak` (no [O III] detected: the systemic is the
  input redshift) and `o3_wing_red` (wing more than 300 km/s redward of the core). Tags are information only: no
  class, flag, measurable or strong-offset rule reads them.
- The Hβ complex gains a broad [O III] base, fitted only where the selected fit puts a narrow broad Gaussian
  between the [O III] lines; every other fit is unchanged.
  - The base: a second, broad wing on [O III] λλ4959, 5007, with σ 800–2500 km/s and centre −3000 to +500 km/s,
    and the wing no wider than the base.
  - The trigger: a broad Gaussian centred more than 5500 km/s redward of the systemic velocity with
    FWHM < 0.7 |v|. The complex is then refitted with the base, which is kept unless its BIC is worse by more
    than 10 (`O3_BASE_*` in `constants.py`, `docs/method.md`).
  - On the DESI DR2 Hβ tier, where 1,299 of 2,183 two-peaked class-B fits had a false red peak between the
    [O III] lines, the rule removes 1,103 of them. It changes 12 of 884 genuine-looking double-peaked fits and
    none of 122 visually inspected class-A strong offsets.
  - New measures `o3_base`, `o3_base_trigger`, `o3_base_dbic` and `c50_sys_alt` in the summary row, and the
    decision record `fits['Hbeta']['o3_base']`. The Monte Carlo draws keep the base where the fit kept it.
  - `fit_spectrum(o3_base=False)` and `blrfit fit --no-oiii-base` give the fit of 0.5.0.
- New pins, `tests/data/pins_0.6.0.json`, recorded on the reference stack, and the change of every pinned number
  from 0.3.0 in `tests/data/deltas_0.3.0_to_0.6.0.csv`: the four SDSS spectra move by at most 0.1 km/s; the DESI
  example's Hβ takes two broad Gaussians instead of three and its c50_sys moves by −7 km/s, class C in both.

### Multi-epoch verdicts

- The leave-one-out tags read `rests on one spectrum` and `rests on one time` (were `disappears when one
  spectrum is excluded` and `disappears when one time is excluded`), the words of the paper; the columns
  `rests_on` and `rests_on_time` are unchanged.

### Removed

- `blrfit.rv`, `blrfit.rv_policy`, `blrfit.tiers`, the `blrfit tiers` command, `plot_ccf` and the constants
  only they used, deprecated since 0.4.0 (`rv`) and 0.5.0 (`tiers`): `blrfit pair` and `blrfit multiepoch`
  replace them, and `blrfit rv` or `blrfit tiers` now says so. Pair tables and run directories are unchanged.

### Packaging and documentation

- On PyPI: `python -m pip install blrfit`. Publishing a GitHub release builds the package from its tag and
  uploads it (`.github/workflows/publish.yml`, trusted publishing, no stored token).
- The licence is declared as an SPDX expression (`license = "MIT"`, `license-files`; setuptools ≥ 77).
- The source distribution leaves out `tests/data/multiepoch`; the tests that read it skip without it.
- Continuous integration runs on every pushed branch, installs the built wheel on its own and fits an
  example with it, and runs the example notebooks.
- Two example notebooks beside the quickstart: `inputs.ipynb` (a DESI coadd, SDSS files, a table in other
  units and frames) and `two_epochs.ipynb` (the velocity change between two dated spectra); README links
  that work on PyPI; `CONTRIBUTING.md` and issue templates.

## 0.5.0 (2026-10-26)

The fitter and the pair measurement are unchanged from 0.4.0 (the pinned fits of `tests/data/pins_0.3.0.json`
and the pair tests hold); 0.5.0 adds the multi epoch analysis of pair tables, the chain of Dadiani & Palmese
(2026) from the noise model to the binary-fraction limit, and deprecates the candidate tiers.

- `blrfit multiepoch`, with the stages `calibrate`, `verdicts`, `orbits`, `population` and `fraction`
  (`docs/multiepoch.md`): the noise model calibrated on objects whose broad lines should not move (a jitter
  per spectrum by instrument, an offset of one object's SDSS or BOSS spectra against its DESI ones, a
  per-pair term from closed loops, and the wandering of the broad line as a damped random walk in units of
  its width); for every object and line a generalized-least-squares velocity curve on all its measured pairs
  with a stable profile and the verdict moving (p < 2.7e-3), constant, profile variable or not measurable,
  with the tags (steady, allowed by its mass or faster, disappears when one spectrum or one time is excluded,
  width changes, ...); the circular orbits the virial mass allows fitted to every curve; strong offsets
  against matched objects; and the fraction of strong offsets that can be binaries, against the period.
- Python: `blrfit.multiepoch` (`Inputs`, `run_calibration`, `run_verdicts`, `run_orbits`, `run_population`,
  `run_fraction`, `check_spectra`, `analyze`, `Calibration`, the behavior groups of the robust movers).
- A regression test on a frozen extract of the paper's catalog (38 objects, 6,092 pair rows) reproduces the
  paper's verdicts, tags and curves to the printed digits and the orbit summaries of its candidate lines.
- `blrfit.tiers` and `blrfit tiers` are deprecated: the verdicts replace the tiers, which judged each object by
  its best single pair; the module is imported on first use, with a warning, and `blrfit pair` no longer
  writes a tier table.
- `blrfit.rv` stays deprecated and imported on first use; its removal, announced for 0.5, is deferred.
- Validation: the single-spectrum uncertainty study repeated with the 0.4.0 wheel on the same roster and criteria (`validation/uncertainty_20261010`, Perlmutter job 60292783); the offset errors pass all 24 of their criteria again, five width and flux coverage tests of Hβ on the DESI grid stay inconclusive (`docs/validation.md`).

## 0.4.0 (2026-10-10)

The fitter is unchanged from 0.3.0rc1 (the pinned fits of `tests/data/pins_0.3.0.json` hold);
0.4.0 adds the velocity changes between epochs and the candidate tiers, and closes 0.3.0.

- `blrfit pair`: the velocity change of each broad line between the dated spectra of one
  object, by a template cross-correlation: one epoch's fitted profile is slid across the
  other epoch's continuum- and narrow-subtracted data, in both directions, with
  statistical errors from the pixel noise and a calibrated term per line. A shape
  statistic separates a moved profile from a changed one; screens on the two directions,
  the flux scales, a second minimum and the narrow-line frame withhold doubtful pairs.
  Writes pair, target and tier tables and one figure per pair; takes spectra, saved fits
  or a public search.
- `blrfit tiers`: candidate tiers of the objects of pair tables (disk, binary, platinum for
  both lines, almost, profile, stable, none), with an orbital bound at the virial mass.
- `physics`: virial masses (Greene & Ho 2005; Vestergaard & Peterson 2006), the radius of
  the broad-line region (Bentz et al. 2013) and the largest orbital velocity change.
- Tables can be written and read as CSV.
- Python: `measure_pair`, `pair_record`, `enumerate_pairs`, `classify_target`,
  `classify_table`, `target_mass`, `plot_pair`.
- `target_mass`: the 5100 Å luminosity of a fit flagged `pl_unphysical` is the value implied by
  the broad Hα (or Hβ) luminosity through Greene & Ho (2005), not the power law, which is 0.3 dex
  too faint for such fits; `l5100_source` and `l5100_pl` record the choice (`l5100_from_line`).
- `blrfit.rv`, the earlier cross-correlation, is deprecated: it is imported on first use, with a
  warning, and will be removed in 0.5; its 0.1.0 calibration constants are marked superseded.
- Python 3.14 is tested and declared.
- `validation/uncertainty_20261010`: the single-spectrum uncertainty study prepared for repetition
  with this release (the protocol of 2026-10-03; `prepare.py`, `run.sbatch`, `finish.py`).

## 0.3.0rc1 (2026-10-05)

Fitted numbers change: on 823 SDSS spectra of the Liu et al. (2014) and Eracleous et al.
(2012) objects, the Hβ class changed for 2.7 per cent and Δv moved by more than
100 km/s for 31 Hβ and 6 Hα fits (`tests/data/deltas_anchor_0.2.0_to_0.3.0.csv`).

- The continuum fit starts from several points (four with a host) and keeps the best; a single
  start could stop in a local minimum without a host.
- Equally good decompositions are all measured; a spread of Δv above 100 km/s is flagged
  `degenerate`.
- New flags: `pl_unphysical`, `param_at_bound` (line velocities), `residual_outliers`,
  `ebv_assumed_zero`; Monte Carlo warnings join the line flags, and the errors of a line
  whose draws split between solutions are withheld.
- Bad pixels are masked with two neighbours on each side; SDSS and generic spectra are
  dereddened with SFD98 when the `dust` extra is installed.
- SDSS spectra are read with the inverse-variance mask by default, as in every validation;
  `--sdss-mask-policy conservative` (the 0.2.0 default) also drops every flagged pixel.
- Several spectra per call (`--list`, `--jobs`) with one catalogue table; readable names for
  public fits; a grouped `--help`. The `rv` command is removed (`blrfit.rv` stays, experimental).
- Python 3.10 or later; documentation rewritten as a method, inputs, outputs and validation page.

## 0.2.0 (2026-10-04)

- DESI is the default input; public spectra are found by TARGETID or position in DESI DR1/EDR
  and SDSS DR17, and generic FITS tables, rows and images are read with declared columns.
- SDSS pixels flagged by the pipeline mask are excluded on the command line.
- Monte Carlo errors use the pixel noise without the fitting floor; they are labelled
  conditional, and the DESI repeat-spectrum formula is no longer reported as an error.
- A 2,640-spectrum study of the Monte Carlo errors: 67 criteria pass, 5 are inconclusive.

## 0.2.0rc1 (2026-09-28)

- Corrections from an audit of the 0.1.0 fitter, each with its effect on the results, and the
  ultraviolet Fe II width policy made explicit.

## 0.1.0 (2026-09-13)

- First public release: the single-epoch model, profile measures, classes and flags, Monte
  Carlo errors, the between-epoch cross-correlation, and readers for SDSS, DESI and tables.
