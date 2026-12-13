"""The Fisher matrix with the LISA response (fastlisaresponse and lisatools)."""

import numpy as np
import pytest

from cases import DT, T_OBS, TEST_PARAMS
from conftest import RESPONSE_INSTALL_HINT, response_status
from stableemrifisher.utils.analysis import inner_product

pytestmark = pytest.mark.slow

# qS: with a response, the stable derivative differentiates the sky angles by
# finite differences of the response-wrapped waveform
PARAM_NAMES = TEST_PARAMS + ["dist", "qS"]


@pytest.fixture(scope="module")
def make_response_sef(model, backend):
    ok, text = response_status()
    if not ok:
        pytest.skip(f"LISA response packages: {text}. {RESPONSE_INSTALL_HINT}")

    from fastlisaresponse import ResponseWrapper
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.sensitivity import A1TDISens, E1TDISens, get_sensitivity

    from stableemrifisher.fisher import StableEMRIFisher

    def make(deriv_type):
        return StableEMRIFisher(
            waveform_class=model.waveform_class,
            waveform_class_kwargs=model.generator_kwargs(backend),
            ResponseWrapper=ResponseWrapper,
            ResponseWrapper_kwargs=dict(
                Tobs=T_OBS,
                dt=DT,
                index_lambda=8,
                index_beta=7,
                t0=10000.0,
                remove_garbage="zero",
                flip_hx=True,
                is_ecliptic_latitude=False,
                # on the same backend as the response (by default, a GPU if there is one)
                orbits=EqualArmlengthOrbits(force_backend=backend.few_backend),
                order=20,
                tdi="1st generation",
                tdi_chan="AE",
                force_backend=backend.few_backend,
            ),
            noise_model=get_sensitivity,
            noise_kwargs=[{"sens_fn": A1TDISens}, {"sens_fn": E1TDISens}],
            deriv_type=deriv_type,
            der_order=4,
            use_gpu=backend.use_gpu,
        )

    return make


@pytest.fixture(scope="module")
def response_run(make_response_sef, model):
    sef = make_response_sef("stable")
    deltas = model.case.deltas(PARAM_NAMES)
    F = sef(model.wave_params, param_names=PARAM_NAMES, deltas=deltas, keep_derivatives=True)
    return dict(F=F, sef=sef, deltas=deltas)


def test_response_fisher(response_run, model):
    sef, F = response_run["sef"], response_run["F"]
    assert sef.waveform.shape[0] == 2  # A and E
    assert sef.fisher_check["positive_definite"]
    i = PARAM_NAMES.index("dist")
    np.testing.assert_allclose(
        F[i, i] * model.wave_params["dist"] ** 2 / sef.SNR2, 1.0, rtol=1e-12
    )


def test_response_stable_matches_direct(make_response_sef, response_run, model, backend):
    stable_sef = response_run["sef"]
    direct_sef = make_response_sef("direct")
    direct_sef(
        model.wave_params,
        param_names=PARAM_NAMES,
        deltas=response_run["deltas"],
        keep_derivatives=True,
    )

    def ip(a, b):
        return float(inner_product(a, b, stable_sef.PSD_funcs, DT, use_gpu=backend.use_gpu))

    for p, d_stable, d_direct in zip(PARAM_NAMES, stable_sef.derivatives, direct_sef.derivatives):
        difference = d_stable - d_direct
        mismatch = ip(difference, difference) / ip(d_direct, d_direct)
        assert mismatch < 1e-8, f"{p}: mismatch {mismatch:.1e}"


def test_response_xyz_correlated_matches_aet(model, backend):
    """Correlated LISA XYZ (3x3 CSD) matches orthogonal uncorrelated AET."""
    ok, text = response_status()
    if not ok:
        pytest.skip(f"LISA response packages: {text}. {RESPONSE_INSTALL_HINT}")

    from fastlisaresponse import ResponseWrapper
    from lisatools.detector import EqualArmlengthOrbits
    from lisatools.sensitivity import (
        A1TDISens,
        E1TDISens,
        T1TDISens,
        XYZ1SensitivityMatrix,
        get_sensitivity,
    )

    from stableemrifisher.fisher import StableEMRIFisher

    common_resp = dict(
        Tobs=T_OBS,
        dt=DT,
        index_lambda=8,
        index_beta=7,
        t0=10000.0,
        remove_garbage="zero",
        flip_hx=True,
        is_ecliptic_latitude=False,
        orbits=EqualArmlengthOrbits(force_backend=backend.few_backend),
        order=20,
        tdi="1st generation",
        force_backend=backend.few_backend,
    )
    sef_aet = StableEMRIFisher(
        waveform_class=model.waveform_class,
        waveform_class_kwargs=model.generator_kwargs(backend),
        ResponseWrapper=ResponseWrapper,
        ResponseWrapper_kwargs=dict(common_resp, tdi_chan="AET"),
        noise_model=get_sensitivity,
        noise_kwargs=[
            {"sens_fn": A1TDISens, "return_type": "PSD"},
            {"sens_fn": E1TDISens, "return_type": "PSD"},
            {"sens_fn": T1TDISens, "return_type": "PSD"},
        ],
        der_order=2,
        use_gpu=backend.use_gpu,
    )
    sef_xyz = StableEMRIFisher(
        waveform_class=model.waveform_class,
        waveform_class_kwargs=model.generator_kwargs(backend),
        ResponseWrapper=ResponseWrapper,
        ResponseWrapper_kwargs=dict(common_resp, tdi_chan="XYZ"),
        noise_model=lambda f: np.asarray(
            XYZ1SensitivityMatrix(f, return_type="PSD").sens_mat
        ),
        noise_kwargs={},
        der_order=2,
        use_gpu=backend.use_gpu,
    )
    subset = ["m1", "dist", "qS"]
    deltas = model.case.deltas(subset)
    F_aet = sef_aet(model.wave_params, param_names=subset, deltas=deltas, fmin=1e-4, fmax=0.04)
    F_xyz = sef_xyz(model.wave_params, param_names=subset, deltas=deltas, fmin=1e-4, fmax=0.04)
    np.testing.assert_allclose(sef_xyz.SNR2, sef_aet.SNR2, rtol=1e-10)
    np.testing.assert_allclose(F_xyz, F_aet, rtol=1e-10)
