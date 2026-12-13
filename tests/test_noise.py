"""PSDs on the waveform's frequency grid, one per channel of the waveform."""

import numpy as np
import pytest

from stableemrifisher.utils.noise import generate_psd

pytestmark = pytest.mark.fast

N = 1000
DT = 10.0


def flat_psd(f, level=1.0):
    return np.full(len(f), level)


def two_channel_psd(f):
    return np.array([np.full(len(f), 1.0), np.full(len(f), 2.0)])


@pytest.mark.parametrize("n_channels", [1, 2, 3])
def test_one_psd_for_every_channel(backend, n_channels):
    waveform = backend.xp.zeros((n_channels, N))
    PSD = generate_psd(waveform, DT, noise_PSD=flat_psd, noise_kwargs={}, use_gpu=backend.use_gpu)
    assert len(PSD) == n_channels
    for psd in PSD:
        assert psd.shape == (N // 2,)
        assert float(psd[0]) == 1.0


def test_one_psd_per_call(backend):
    waveform = backend.xp.zeros((2, N))
    PSD = generate_psd(
        waveform, DT, noise_PSD=flat_psd, noise_kwargs=[{"level": 1.0}, {"level": 2.0}],
        use_gpu=backend.use_gpu,
    )
    assert [float(psd[0]) for psd in PSD] == [1.0, 2.0]


def test_several_channels_per_call(backend):
    waveform = backend.xp.zeros((2, N))
    PSD = generate_psd(waveform, DT, noise_PSD=two_channel_psd, noise_kwargs={}, use_gpu=backend.use_gpu)
    assert [float(psd[0]) for psd in PSD] == [1.0, 2.0]


def test_extra_psds_are_dropped(backend):
    PSD = generate_psd(
        backend.xp.zeros(N), DT, noise_PSD=two_channel_psd, noise_kwargs={}, use_gpu=backend.use_gpu
    )
    assert [float(psd[0]) for psd in PSD] == [1.0]


def test_too_few_psds_are_rejected(backend):
    waveform = backend.xp.zeros((3, N))
    with pytest.raises(ValueError, match="3 channels"):
        generate_psd(
            waveform, DT, noise_PSD=flat_psd, noise_kwargs=[{"level": 1.0}, {"level": 2.0}],
            use_gpu=backend.use_gpu,
        )


def correlated_matrix_psd(f, n_channels=3, rho=0.25):
    S = np.zeros((n_channels, n_channels, len(f)), dtype=np.float64)
    for i in range(n_channels):
        for j in range(n_channels):
            S[i, j] = (i + 1.0) if i == j else rho
    return S


def test_correlated_matrix_psd_returned_with_3d_shape(backend):
    waveform = backend.xp.zeros((3, N))
    PSD = generate_psd(
        waveform, DT, noise_PSD=correlated_matrix_psd, noise_kwargs={}, use_gpu=backend.use_gpu
    )
    assert isinstance(PSD, backend.xp.ndarray)
    assert PSD.shape == (3, 3, N // 2)
    assert float(PSD[0, 0, 0]) == 1.0
    assert float(PSD[0, 1, 0]) == 0.25


def test_correlated_matrix_psd_slices_leading_submatrix(backend):
    waveform = backend.xp.zeros((2, N))
    PSD = generate_psd(
        waveform, DT, noise_PSD=correlated_matrix_psd, noise_kwargs={}, use_gpu=backend.use_gpu
    )
    assert PSD.shape == (2, 2, N // 2)
    assert float(PSD[1, 1, 0]) == 2.0
    assert float(PSD[0, 1, 0]) == 0.25


def test_correlated_matrix_psd_validation(backend):
    waveform = backend.xp.zeros((3, N))
    with pytest.raises(ValueError, match="3 channels"):
        generate_psd(
            waveform,
            DT,
            noise_PSD=correlated_matrix_psd,
            noise_kwargs={"n_channels": 2},
            use_gpu=backend.use_gpu,
        )
    with pytest.raises(ValueError, match="multiple noise_kwargs"):
        generate_psd(
            waveform,
            DT,
            noise_PSD=correlated_matrix_psd,
            noise_kwargs=[{}, {}],
            use_gpu=backend.use_gpu,
        )
    with pytest.raises(ValueError, match="square"):
        generate_psd(
            waveform,
            DT,
            noise_PSD=lambda f: np.ones((3, 2, len(f))),
            noise_kwargs={},
            use_gpu=backend.use_gpu,
        )
    with pytest.raises(ValueError, match="frequency length"):
        generate_psd(
            waveform,
            DT,
            noise_PSD=lambda f: np.ones((3, 3, len(f) - 1)),
            noise_kwargs={},
            use_gpu=backend.use_gpu,
        )
    with pytest.raises(ValueError, match="1D complex"):
        generate_psd(
            backend.xp.zeros(N, dtype=complex),
            DT,
            noise_PSD=correlated_matrix_psd,
            noise_kwargs={},
            use_gpu=backend.use_gpu,
        )
    with pytest.raises(ValueError, match="1D, 2D, or 3D"):
        generate_psd(
            waveform,
            DT,
            noise_PSD=lambda f: np.ones((2, 2, 2, len(f))),
            noise_kwargs={},
            use_gpu=backend.use_gpu,
        )
