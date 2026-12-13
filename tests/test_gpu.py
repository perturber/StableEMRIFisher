"""The GPU gives the same results as the CPU. Skipped without a GPU."""

import numpy as np
import pytest

from cases import TEST_PARAMS
from conftest import CPU
from stableemrifisher.utils.analysis import inner_product

pytestmark = [pytest.mark.fast, pytest.mark.gpu]


def test_inner_product(gpu):
    rng = np.random.default_rng(0)
    a, b = rng.normal(scale=1e-20, size=(2, 2, 4096))
    PSD = np.full((2, 2048), 1e-40)
    on_cpu = inner_product(a, b, PSD, 10.0)
    on_gpu = inner_product(
        gpu.xp.asarray(a), gpu.xp.asarray(b), gpu.xp.asarray(PSD), 10.0, use_gpu=True
    )
    np.testing.assert_allclose(float(on_gpu), float(on_cpu), rtol=1e-12)


def test_correlated_inner_product(gpu):
    rng = np.random.default_rng(1)
    a, b = rng.normal(scale=1e-20, size=(2, 3, 4096))
    S = np.zeros((3, 3, 2048), dtype=np.complex128)
    for i in range(3):
        S[i, i] = (i + 1.0) * 1e-40
    S[0, 1] = (0.3 + 0.1j) * 1e-40
    S[1, 0] = S[0, 1].conj()
    S[1, 2] = (-0.2 + 0.15j) * 1e-40
    S[2, 1] = S[1, 2].conj()
    on_cpu = inner_product(a, b, S, 10.0)
    on_gpu = inner_product(
        gpu.xp.asarray(a), gpu.xp.asarray(b), gpu.xp.asarray(S), 10.0, use_gpu=True
    )
    np.testing.assert_allclose(float(on_gpu), float(on_cpu), rtol=1e-12)

    # Non-positive-definite matrices must raise on GPU (both <=3 and >3 paths)
    for n_ch in (3, 4):
        x = gpu.xp.asarray(rng.normal(scale=1e-20, size=(n_ch, 512)))
        S_bad = np.eye(n_ch)[:, :, None] * np.full((1, 1, 256), 1e-40)
        S_bad[0, 1] = 1.5e-40
        S_bad[1, 0] = 1.5e-40
        with pytest.raises(ValueError, match="positive-definite"):
            inner_product(x, x, gpu.xp.asarray(S_bad), 10.0, use_gpu=True)


def test_waveform_and_fisher(make_sef, model, gpu):
    cpu_sef = make_sef(CPU)
    gpu_sef = make_sef(gpu)
    deltas = model.case.deltas(TEST_PARAMS)

    F_cpu = cpu_sef(model.wave_params, param_names=TEST_PARAMS, deltas=deltas)
    F_gpu = gpu_sef(model.wave_params, param_names=TEST_PARAMS, deltas=deltas)

    waveform_gpu = gpu.to_numpy(gpu_sef.waveform)
    assert np.abs(waveform_gpu - cpu_sef.waveform).max() < 1e-8 * np.abs(cpu_sef.waveform).max()

    scale = 1.0 / np.sqrt(np.diag(F_cpu))
    difference = np.abs(F_gpu - F_cpu) * np.outer(scale, scale)
    assert difference.max() < 1e-6
