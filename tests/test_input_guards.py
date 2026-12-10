"""Inputs that used to be fitted into a silent wrong answer, or to fail later with
a misleading message, are refused or handled where they arise."""

import warnings

import numpy as np
import pytest

from blrfit.model.continuum import fit_continuum_host
from blrfit.model.fit import fit_spectrum
from synth import make_spectrum


def _quiet(fn, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kw)


def test_continuum_without_pixels_outside_the_complexes_is_refused():
    """A cut-out of the Halpha complex (6410-6790 A rest) leaves no continuum pixel;
    least squares on no residual used to return the starting values as a
    successful continuum (2.5 times too low, equivalent width 5.6 times too high)."""
    z = 0.1
    sp = make_spectrum(z=z, snr=20, broad=[dict(line="Halpha", v=1500.0, fwhm=4000.0, ew=300.0)], seed=1)
    wr = sp["wave"] / (1 + z)
    s = (wr > 6410.0) & (wr < 6790.0)
    with pytest.raises(ValueError, match="outside the line complexes"):
        _quiet(fit_spectrum, sp["wave"][s], sp["flux"][s], sp["ivar"][s], z, complexes=("Halpha",))


def test_host_is_not_subtracted_when_the_blue_flux_sum_is_not_positive():
    """A flux summed over 4200-5000 A that is not positive (sky over-subtraction):
    the clamped denominator gave host fractions near 1e33 that passed the 0.1 cut."""
    z = 0.1
    sp = make_spectrum(
        z=z, snr=20, host_frac=0.5, broad=[dict(line="Halpha", v=0.0, fwhm=4000.0, ew=300.0)], seed=3
    )
    wave, flux, ivar = sp["wave"], sp["flux"].copy(), sp["ivar"].copy()
    wr = wave / (1 + z)
    blue = (wr > 4150) & (wr < 5050)
    flux[blue] -= 3.0 * np.median(flux[blue])
    assert flux[(wr > 4200) & (wr < 5000)].sum() < 0
    d, total, host, info = _quiet(fit_continuum_host, wr, flux * (1 + z), ivar / (1 + z) ** 2)
    assert not info["applied"] and not np.any(host)
    assert info["n_gal"] == 0 or np.isnan(info["host_frac_4200_5000"])


@pytest.mark.parametrize(
    "kw, match",
    [
        (dict(z=np.nan), "z must be"),
        (dict(z=-1.0), "z must be"),
        (dict(z=np.inf), "z must be"),
        (dict(sig_broad_min=np.nan), "sig_broad_min"),
    ],
)
def test_invalid_arguments_of_the_fit_are_refused(kw, match):
    sp = make_spectrum(z=0.1, snr=20, broad=[dict(line="Halpha", v=0.0, fwhm=4000.0, ew=300.0)], seed=2)
    kw = dict(kw)
    z = kw.pop("z", 0.1)
    with pytest.raises(ValueError, match=match):
        fit_spectrum(sp["wave"], sp["flux"], sp["ivar"], z, complexes=("Halpha",), **kw)


def test_fully_repeated_wavelengths_are_refused():
    """Two exposures concatenated: the median pixel spacing is zero and the line
    measurements divided by it (ZeroDivisionError after the whole fit)."""
    sp = make_spectrum(z=0.1, snr=20, broad=[dict(line="Halpha", v=0.0, fwhm=4000.0, ew=300.0)], seed=2)
    w, f, iv = (np.repeat(sp[k], 2) for k in ("wave", "flux", "ivar"))
    with pytest.raises(ValueError, match="wavelength steps are zero"):
        fit_spectrum(w, f, iv, 0.1, complexes=("Halpha",))


def test_descending_wavelengths_give_the_increasing_fit():
    sp = make_spectrum(z=0.1, snr=20, broad=[dict(line="Halpha", v=300.0, fwhm=4000.0, ew=300.0)], seed=6)
    up = _quiet(fit_spectrum, sp["wave"], sp["flux"], sp["ivar"], 0.1, complexes=("Halpha",))
    down = _quiet(
        fit_spectrum, sp["wave"][::-1], sp["flux"][::-1], sp["ivar"][::-1], 0.1, complexes=("Halpha",)
    )
    for k in ("c50_sys", "fwhm", "broad_flux"):
        assert down["meas"]["Halpha"][k] == up["meas"]["Halpha"][k]
    assert down["cls"]["Halpha"]["label"] == up["cls"]["Halpha"]["label"]


def test_repeats_in_camera_overlaps_are_fitted():
    """Camera arrays concatenated without a coadd repeat the wavelengths of the
    overlaps (a few per cent of the pixels); such a spectrum is fitted as before."""
    sp = make_spectrum(z=0.1, snr=20, broad=[dict(line="Halpha", v=300.0, fwhm=4000.0, ew=300.0)], seed=7)
    n = sp["wave"].size
    rep_idx = np.arange(n // 3, n // 3 + 60)
    order = np.sort(np.concatenate([np.arange(n), rep_idx]), kind="stable")
    w, f, iv = sp["wave"][order], sp["flux"][order], sp["ivar"][order]
    r = _quiet(fit_spectrum, w, f, iv, 0.1, complexes=("Halpha",))
    ref = _quiet(fit_spectrum, sp["wave"], sp["flux"], sp["ivar"], 0.1, complexes=("Halpha",))
    assert abs(r["meas"]["Halpha"]["c50_sys"] - ref["meas"]["Halpha"]["c50_sys"]) < 10.0
