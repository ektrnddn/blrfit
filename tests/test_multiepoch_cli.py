"""The multiepoch command: its stages run from the command line on the frozen extract, and the removed tiers
command says what replaces it."""

import os

import pytest

from blrfit import cli

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "multiepoch")
if not os.path.isdir(DATA):  # the extract is in the repository, not in the source distribution
    pytest.skip("tests/data/multiepoch is not in this copy", allow_module_level=True)


def tables():
    return [
        "--pairs", os.path.join(DATA, "pairs.csv.gz"),
        "--catalog", os.path.join(DATA, "catalog.fits"),
        "--masses", os.path.join(DATA, "masses.fits"),
        "--facts", os.path.join(DATA, "facts.csv"),
        "--all-fits", os.path.join(DATA, "all_fits.fits"),
    ]  # fmt: skip


def test_verdicts_and_population_from_the_command_line(tmp_path):
    out = str(tmp_path / "run")
    rc = cli.main(
        [
            "multiepoch",
            "verdicts",
            *tables(),
            "--calibration",
            os.path.join(DATA, "CALIBRATION.json"),
            "--out",
            out,
            "--quiet",
        ]
    )
    assert rc == 0
    for name in ("verdicts.csv", "objects.csv", "VERDICTS.md"):
        assert os.path.exists(os.path.join(out, name))
    rc = cli.main(["multiepoch", "population", *tables(), "--run", out, "--seeds", "3", "--quiet"])
    assert rc == 0
    assert os.path.exists(os.path.join(out, "POPULATION.md"))


def test_calibrate_from_the_command_line(tmp_path):
    """The calibration on the extract runs end to end (its values are those of 38 objects, not the paper's)."""
    out = str(tmp_path / "cal")
    rc = cli.main(["multiepoch", "calibrate", *tables(), "--out", out, "--nboot", "2", "--quiet"])
    assert rc == 0
    assert os.path.exists(os.path.join(out, "CALIBRATION.json"))


def test_help_lists_the_stages(capsys):
    with pytest.raises(SystemExit):
        cli.main(["multiepoch", "--help"])
    text = capsys.readouterr().out
    for stage in ("calibrate", "verdicts", "orbits", "population", "fraction"):
        assert stage in text


def test_tiers_are_removed(capsys):
    import blrfit

    assert not hasattr(blrfit, "tiers") and not hasattr(blrfit, "rv")
    with pytest.raises(SystemExit) as e:
        cli.main(["tiers", "pairs.ecsv"])
    assert e.value.code == 2 and "blrfit multiepoch" in capsys.readouterr().err
