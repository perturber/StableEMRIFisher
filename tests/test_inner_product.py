"""Noise-weighted inner products, checked against closed-form results.

The signals are sinusoids at exact Fourier frequencies, in white noise of
PSD S0, for which the inner product is known exactly: a sinusoid of amplitude
A at a positive frequency below Nyquist has (h|h) = A^2 N dt / S0, and
sinusoids at different frequencies, or sine and cosine at the same frequency,
are orthogonal.
"""

import numpy as np
import pytest

from stableemrifisher.utils.analysis import (
    fisher_matrix,
    fourier_coefficients,
    inner_product,
    inner_product_fd,
    optimal_snr,
)
from stableemrifisher.utils.utils import tukey

pytestmark = pytest.mark.fast

N = 4096
DT = 10.0
S0 = 1e-40
RTOL = 1e-12


def sinusoid(k, amplitude=1e-20, phase=0.0):
    """Sinusoid at the k-th Fourier frequency k / (N dt)."""
    return amplitude * np.sin(2 * np.pi * k * np.arange(N) / N + phase)


def psd(backend, n_channels=1, level=S0):
    return [backend.xp.full(N // 2, level) for _ in range(n_channels)]


def close(a, b, rtol=RTOL):
    return np.isclose(float(a), float(b), rtol=rtol, atol=0.0)


def random_channels(seed, n_channels=2):
    return np.random.default_rng(seed).normal(scale=1e-20, size=(n_channels, N))


@pytest.mark.parametrize("k", [1, 37, N // 2 - 1])
def test_sinusoid_norm(backend, k):
    A = 3e-20
    h = backend.xp.asarray(sinusoid(k, A))
    expected = A**2 * N * DT / S0
    assert close(inner_product(h, h, psd(backend), DT, use_gpu=backend.use_gpu), expected)
    assert close(optimal_snr(h, psd(backend), DT, use_gpu=backend.use_gpu), np.sqrt(expected))


def test_orthogonality(backend):
    xp = backend.xp
    a = xp.asarray(sinusoid(37))
    b = xp.asarray(sinusoid(80))
    c = xp.asarray(sinusoid(37, phase=np.pi / 2))
    norm = inner_product(a, a, psd(backend), DT, use_gpu=backend.use_gpu)
    for other in (b, c):
        overlap = inner_product(a, other, psd(backend), DT, use_gpu=backend.use_gpu)
        assert abs(float(overlap)) < 1e-12 * float(norm)


def test_symmetry_linearity_and_scaling(backend):
    xp = backend.xp
    a = xp.asarray(random_channels(1))
    b = xp.asarray(random_channels(2))
    S = psd(backend, 2)

    def ip(x, y, PSD=S, **kwargs):
        return inner_product(x, y, PSD, DT, use_gpu=backend.use_gpu, **kwargs)

    assert close(ip(a, b), ip(b, a))
    assert close(ip(2.5 * a + b, b), 2.5 * ip(a, b) + ip(b, b))
    assert close(ip(a, b, PSD=psd(backend, 2, 2 * S0)), ip(a, b) / 2)
    assert close(ip(a, a, normalize=True), 1.0)
    assert float(ip(a, a)) > 0.0


def test_channels_add(backend):
    xp = backend.xp
    a = random_channels(3)
    b = random_channels(4)
    total = inner_product(xp.asarray(a), xp.asarray(b), psd(backend, 2), DT, use_gpu=backend.use_gpu)
    per_channel = [
        inner_product(xp.asarray(a[i]), xp.asarray(b[i]), psd(backend), DT, use_gpu=backend.use_gpu)
        for i in range(2)
    ]
    assert close(total, sum(per_channel))


def test_complex_input_is_plus_and_cross(backend):
    """h+ - i hx gives the same inner product as the two channels [h+, hx]."""
    xp = backend.xp
    a = random_channels(5)
    b = random_channels(6)
    complex_ip = inner_product(
        xp.asarray(a[0] - 1j * a[1]), xp.asarray(b[0] - 1j * b[1]), psd(backend), DT,
        use_gpu=backend.use_gpu,
    )
    real_ip = inner_product(xp.asarray(a), xp.asarray(b), psd(backend, 2), DT, use_gpu=backend.use_gpu)
    assert close(complex_ip, real_ip)


def test_frequency_limits(backend):
    xp = backend.xp
    k = 100
    f_k = k / (N * DT)
    h = xp.asarray(sinusoid(k))
    full = inner_product(h, h, psd(backend), DT, use_gpu=backend.use_gpu)

    def ip(**kwargs):
        return inner_product(h, h, psd(backend), DT, use_gpu=backend.use_gpu, **kwargs)

    # outside the signal's frequency, only FFT round-off remains
    def vanishes(x):
        return abs(float(x)) < 1e-12 * float(full)

    assert close(ip(fmin=0.5 * f_k, fmax=2 * f_k), full)
    assert vanishes(ip(fmin=1.5 * f_k))
    assert vanishes(ip(fmax=0.5 * f_k))

    freq = np.fft.rfftfreq(N, DT)[1:]
    assert close(ip(freq_mask=(freq > 0.5 * f_k) & (freq < 2 * f_k)), full)
    assert vanishes(ip(freq_mask=freq > 1.5 * f_k))


def test_window(backend):
    xp = backend.xp
    a = xp.asarray(random_channels(7))
    b = xp.asarray(random_channels(8))
    w = tukey(N, alpha=0.2, use_gpu=backend.use_gpu)
    windowed = inner_product(a, b, psd(backend, 2), DT, window=w, use_gpu=backend.use_gpu)
    by_hand = inner_product(w * a, w * b, psd(backend, 2), DT, use_gpu=backend.use_gpu)
    assert close(windowed, by_hand)


def test_fisher_matrix_is_matrix_of_inner_products(backend):
    xp = backend.xp
    derivatives = [xp.asarray(random_channels(seed)) for seed in range(10, 14)]
    S = psd(backend, 2)
    F = fisher_matrix(derivatives, S, DT, use_gpu=backend.use_gpu)
    expected = np.array(
        [[float(inner_product(a, b, S, DT, use_gpu=backend.use_gpu)) for b in derivatives] for a in derivatives]
    )
    assert np.array_equal(F, F.T)
    np.testing.assert_allclose(F, expected, rtol=RTOL, atol=0.0)


def test_coefficients_on_different_grids_are_rejected(backend):
    xp = backend.xp
    a = fourier_coefficients(xp.asarray(sinusoid(5)), DT, use_gpu=backend.use_gpu)
    shorter = fourier_coefficients(xp.asarray(sinusoid(5)[: N // 2]), DT, use_gpu=backend.use_gpu)
    complex_ = fourier_coefficients(xp.asarray(sinusoid(5) + 0j), DT, use_gpu=backend.use_gpu)
    with pytest.raises(ValueError):
        inner_product_fd(a, shorter, psd(backend), use_gpu=backend.use_gpu)
    with pytest.raises(ValueError):
        inner_product_fd(a, complex_, psd(backend), use_gpu=backend.use_gpu)


# ------------------------------------------------ correlated noise matrices


def _diagonal_csd(levels):
    """Build a (C, C, N // 2) diagonal noise matrix from per-channel 1D PSDs."""
    C = len(levels)
    S = np.zeros((C, C, N // 2), dtype=np.float64)
    for i, s_i in enumerate(levels):
        S[i, i] = s_i
    return S


def test_correlated_diagonal_matches_uncorrelated(backend):
    xp = backend.xp
    rng = np.random.default_rng(100)
    a = xp.asarray(random_channels(11, n_channels=3))
    b = xp.asarray(random_channels(12, n_channels=3))
    freqs = np.fft.rfftfreq(N, DT)[1:]
    diag_psds = [
        S0 * (1.0 + (freqs / freqs[-1]) ** 2),
        2.5 * S0 * (1.0 + 0.3 * np.sin(np.linspace(0, 5, N // 2)) ** 2),
        0.7 * S0 * np.ones(N // 2),
    ]
    S_mat = xp.asarray(_diagonal_csd(diag_psds))
    S_uncorr = [xp.asarray(s) for s in diag_psds]

    ip_mat = inner_product(a, b, S_mat, DT, use_gpu=backend.use_gpu)
    ip_uncorr = inner_product(a, b, S_uncorr, DT, use_gpu=backend.use_gpu)
    assert close(ip_mat, ip_uncorr)

    # nested Python list of lists works too
    S_nested = [[xp.asarray(S_mat[i, j]) for j in range(3)] for i in range(3)]
    assert close(inner_product(a, b, S_nested, DT, use_gpu=backend.use_gpu), ip_uncorr)

    # 1-channel (1, 1, N // 2) matrix matches 1D PSD
    S_1x1 = xp.asarray(_diagonal_csd([diag_psds[0]]))
    assert close(
        inner_product(a[0], b[0], S_1x1, DT, use_gpu=backend.use_gpu),
        inner_product(a[0], b[0], S_uncorr[0], DT, use_gpu=backend.use_gpu),
    )

    # Fisher matrix matches uncorrelated Fisher matrix
    derivs = [xp.asarray(rng.normal(scale=1e-20, size=(3, N))) for _ in range(4)]
    F_mat = fisher_matrix(derivs, S_mat, DT, use_gpu=backend.use_gpu)
    F_uncorr = fisher_matrix(derivs, S_uncorr, DT, use_gpu=backend.use_gpu)
    np.testing.assert_allclose(F_mat, F_uncorr, rtol=RTOL, atol=0.0)


def test_correlated_xyz_to_aet_orthogonal_invariance(backend):
    """Equal-arm LISA XYZ correlated noise inner product equals uncorrelated AET."""
    xp = backend.xp
    # Orthogonal XYZ -> AET transformation (U @ U.T = I)
    U = np.array(
        [
            [-1.0 / np.sqrt(2.0), 0.0, 1.0 / np.sqrt(2.0)],
            [1.0 / np.sqrt(6.0), -2.0 / np.sqrt(6.0), 1.0 / np.sqrt(6.0)],
            [1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)],
        ]
    )
    freqs = np.fft.rfftfreq(N, DT)[1:]
    # Equal-arm LISA-like correlated XYZ matrix: S_diag + S_off (rho = -0.35)
    S_diag = S0 * (1.0 + 2.0 * (freqs / freqs[-1]) ** 2)
    S_off = -0.35 * S_diag * (1.0 - 0.2 * (freqs / freqs[-1]))
    S_xyz = np.empty((3, 3, N // 2), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            S_xyz[i, j] = S_diag if i == j else S_off

    # U diagonalizes S_xyz into S_A, S_E, S_T
    S_aet_mat = np.einsum("ai,ijf,bj->abf", U, S_xyz, U)
    S_aet_diag = [S_aet_mat[i, i] for i in range(3)]

    a_xyz = random_channels(21, n_channels=3)
    b_xyz = random_channels(22, n_channels=3)
    a_aet = U @ a_xyz
    b_aet = U @ b_xyz

    ip_xyz = inner_product(
        xp.asarray(a_xyz), xp.asarray(b_xyz), xp.asarray(S_xyz), DT, use_gpu=backend.use_gpu
    )
    ip_aet = inner_product(
        xp.asarray(a_aet),
        xp.asarray(b_aet),
        [xp.asarray(s) for s in S_aet_diag],
        DT,
        use_gpu=backend.use_gpu,
    )
    assert close(ip_xyz, ip_aet)

    ov_xyz = inner_product(
        xp.asarray(a_xyz),
        xp.asarray(b_xyz),
        xp.asarray(S_xyz),
        DT,
        normalize=True,
        use_gpu=backend.use_gpu,
    )
    ov_aet = inner_product(
        xp.asarray(a_aet),
        xp.asarray(b_aet),
        [xp.asarray(s) for s in S_aet_diag],
        DT,
        normalize=True,
        use_gpu=backend.use_gpu,
    )
    assert close(ov_xyz, ov_aet)

    snr_xyz = optimal_snr(xp.asarray(a_xyz), xp.asarray(S_xyz), DT, use_gpu=backend.use_gpu)
    snr_aet = optimal_snr(
        xp.asarray(a_aet), [xp.asarray(s) for s in S_aet_diag], DT, use_gpu=backend.use_gpu
    )
    assert close(snr_xyz, snr_aet)

    derivs_xyz = [random_channels(seed, n_channels=3) for seed in range(30, 34)]
    derivs_aet = [U @ d for d in derivs_xyz]
    F_xyz = fisher_matrix(
        [xp.asarray(d) for d in derivs_xyz], xp.asarray(S_xyz), DT, use_gpu=backend.use_gpu
    )
    F_aet = fisher_matrix(
        [xp.asarray(d) for d in derivs_aet],
        [xp.asarray(s) for s in S_aet_diag],
        DT,
        use_gpu=backend.use_gpu,
    )
    assert np.array_equal(F_xyz, F_xyz.T)
    np.testing.assert_allclose(F_xyz, F_aet, rtol=RTOL, atol=0.0)


def test_correlated_complex_hermitian_and_extreme_scales(backend):
    """Complex Hermitian frequency-dependent CSD with disparate channel scales."""
    xp = backend.xp
    rng = np.random.default_rng(42)
    n_f = N // 2

    # Build frequency-dependent complex Hermitian PD 3x3 matrix with disparate scales
    # (1e-44, 1e-32, 1e-20) to verify diagonal preconditioning.
    scales = np.array([1e-22, 1e-16, 1e-10])
    A = rng.normal(size=(n_f, 3, 3)) + 1j * rng.normal(size=(n_f, 3, 3))
    S_unit = np.einsum("fki,fkj->fij", A.conj(), A) + 2.0 * np.eye(3)[None, :, :]
    S_f = S_unit * scales[None, :, None] * scales[None, None, :]
    S_np = np.moveaxis(S_f, 0, -1)  # (3, 3, n_f)

    a_np = random_channels(50, n_channels=3) * scales[:, None]
    b_np = random_channels(51, n_channels=3) * scales[:, None]

    # Direct reference: 4 df Re sum_f a^H(f) S^{-1}(f) b(f)
    df = 1.0 / (N * DT)
    a_fft = DT * np.fft.rfft(a_np, axis=-1)[:, 1:]
    b_fft = DT * np.fft.rfft(b_np, axis=-1)[:, 1:]
    expected = 0.0
    for f_idx in range(n_f):
        x = np.linalg.solve(S_unit[f_idx], b_fft[:, f_idx] / scales)
        expected += np.real(np.vdot(a_fft[:, f_idx] / scales, x))
    expected *= 4.0 * df

    a, b, S = xp.asarray(a_np), xp.asarray(b_np), xp.asarray(S_np)
    got_ab = inner_product(a, b, S, DT, use_gpu=backend.use_gpu)
    got_ba = inner_product(b, a, S, DT, use_gpu=backend.use_gpu)
    assert close(got_ab, expected, rtol=1e-11)
    assert close(got_ab, got_ba, rtol=1e-12)
    assert close(inner_product(2.5 * a + b, b, S, DT, use_gpu=backend.use_gpu), 2.5 * got_ab + inner_product(b, b, S, DT, use_gpu=backend.use_gpu), rtol=1e-11)
    assert close(inner_product(a, b, 2.0 * S, DT, use_gpu=backend.use_gpu), got_ab / 2.0, rtol=1e-12)
    assert close(inner_product(a, a, S, DT, normalize=True, use_gpu=backend.use_gpu), 1.0, rtol=1e-12)
    assert float(inner_product(a, a, S, DT, use_gpu=backend.use_gpu)) > 0.0

    # Complex 2D input splits into plus and cross sharing S
    c_np = random_channels(52, n_channels=3) * scales[:, None]
    d_np = random_channels(53, n_channels=3) * scales[:, None]
    complex_ip = inner_product(
        xp.asarray(a_np - 1j * c_np),
        xp.asarray(b_np - 1j * d_np),
        S,
        DT,
        use_gpu=backend.use_gpu,
    )
    split_ip = inner_product(a, b, S, DT, use_gpu=backend.use_gpu) + inner_product(
        xp.asarray(c_np), xp.asarray(d_np), S, DT, use_gpu=backend.use_gpu
    )
    assert close(complex_ip, split_ip, rtol=1e-11)

    # Complex (tuple) waveforms also work in fisher_matrix with 3D S
    cplx_derivs = [
        xp.asarray((random_channels(s, 3) - 1j * random_channels(s + 10, 3)) * scales[:, None])
        for s in range(54, 57)
    ]
    F_cplx = fisher_matrix(cplx_derivs, S, DT, use_gpu=backend.use_gpu)
    F_cplx_ref = np.array(
        [[float(inner_product(x, y, S, DT, use_gpu=backend.use_gpu)) for y in cplx_derivs] for x in cplx_derivs]
    )
    np.testing.assert_allclose(F_cplx, F_cplx_ref, rtol=1e-11, atol=0.0)

    # Direct inner_product_fd reuse with 3D S
    a_f = fourier_coefficients(a, DT, use_gpu=backend.use_gpu)
    b_f = fourier_coefficients(b, DT, use_gpu=backend.use_gpu)
    assert close(inner_product_fd(a_f, b_f, S, use_gpu=backend.use_gpu), expected, rtol=1e-11)

    # Complex unitary convention check (distinguishes S^{-1} from S^{-T}):
    # for S = U diag(lam) U^H, (U x | U y)_S == (x | y)_{diag(lam)}
    theta = 0.7
    U_cplx = np.array(
        [
            [np.cos(theta), 1j * np.sin(theta), 0.0],
            [1j * np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.complex128,
    )
    lam = np.array([1.0, 4.0, 2.0]) * S0
    S_u = np.einsum("ij,j,kj->ik", U_cplx, lam, U_cplx.conj())[:, :, None] * np.ones((1, 1, n_f))
    # Verify S_u has non-zero imaginary off-diagonals (S_u != S_u.T)
    assert np.max(np.abs(S_u.imag)) > 0.1 * S0
    a_u = fourier_coefficients(xp.asarray(random_channels(58, 3)), DT, use_gpu=backend.use_gpu)
    b_u = fourier_coefficients(xp.asarray(random_channels(59, 3)), DT, use_gpu=backend.use_gpu)
    from stableemrifisher.utils.analysis import FourierCoefficients

    U_xp = xp.asarray(U_cplx)
    a_rot = FourierCoefficients(U_xp @ a_u.values, a_u.df, a_u.freq_mask)
    b_rot = FourierCoefficients(U_xp @ b_u.values, b_u.df, b_u.freq_mask)
    ip_rot = inner_product_fd(a_rot, b_rot, xp.asarray(S_u), use_gpu=backend.use_gpu)
    ip_diag = inner_product_fd(
        a_u, b_u, [xp.full(n_f, l) for l in lam], use_gpu=backend.use_gpu
    )
    # Transposed S_u^T = S_u^* would give a DIFFERENT value for complex U_cplx
    ip_transposed = inner_product_fd(
        a_rot, b_rot, xp.asarray(np.swapaxes(S_u, 0, 1)), use_gpu=backend.use_gpu
    )
    assert close(ip_rot, ip_diag, rtol=1e-12)
    assert not close(ip_rot, ip_transposed, rtol=1e-3)

    # Fisher matrix matches pairwise inner products
    derivs = [xp.asarray(random_channels(seed, n_channels=3) * scales[:, None]) for seed in range(60, 64)]
    F = fisher_matrix(derivs, S, DT, use_gpu=backend.use_gpu)
    F_ref = np.array(
        [[float(inner_product(x, y, S, DT, use_gpu=backend.use_gpu)) for y in derivs] for x in derivs]
    )
    assert np.array_equal(F, F.T)
    np.testing.assert_allclose(F, F_ref, rtol=1e-11, atol=0.0)


def test_correlated_four_channels_general_cholesky_path(backend):
    """4+ channel correlated CSD exercises the general batched Cholesky fallback."""
    xp = backend.xp
    rng = np.random.default_rng(88)
    n_f = N // 2
    A = rng.normal(size=(n_f, 4, 4)) + 1j * rng.normal(size=(n_f, 4, 4))
    S_f = (np.einsum("fki,fkj->fij", A.conj(), A) + 4.0 * np.eye(4)[None, :, :]) * S0
    S_np = np.moveaxis(S_f, 0, -1)

    a_np = random_channels(89, n_channels=4)
    b_np = random_channels(90, n_channels=4)
    df = 1.0 / (N * DT)
    a_fft = DT * np.fft.rfft(a_np, axis=-1)[:, 1:]
    b_fft = DT * np.fft.rfft(b_np, axis=-1)[:, 1:]
    expected = 4.0 * df * sum(
        np.real(np.vdot(a_fft[:, f], np.linalg.solve(S_f[f], b_fft[:, f])))
        for f in range(n_f)
    )

    a, b, S = xp.asarray(a_np), xp.asarray(b_np), xp.asarray(S_np)
    assert close(inner_product(a, b, S, DT, use_gpu=backend.use_gpu), expected, rtol=1e-11)
    assert close(inner_product(a, a, S, DT, normalize=True, use_gpu=backend.use_gpu), 1.0)
    derivs = [a, b]
    F = fisher_matrix(derivs, S, DT, use_gpu=backend.use_gpu)
    assert close(F[0, 1], expected, rtol=1e-11)
    assert np.array_equal(F, F.T)


def test_correlated_frequency_mask_ignores_masked_out_singularities(backend):
    xp = backend.xp
    freqs = np.fft.rfftfreq(N, DT)[1:]
    k = 100
    f_k = k / (N * DT)
    a = np.vstack([sinusoid(k, 2e-20), sinusoid(k, 1e-20)])

    S = np.zeros((2, 2, N // 2), dtype=np.float64)
    S[0, 0] = S0
    S[1, 1] = S0
    S[0, 1] = 0.4 * S0
    S[1, 0] = 0.4 * S0

    # Put singular/zero entries outside [0.5 f_k, 2 f_k]
    in_band = (freqs > 0.5 * f_k) & (freqs < 2.0 * f_k)
    S_masked = S.copy()
    S_masked[:, :, ~in_band] = 0.0

    ref = inner_product(
        xp.asarray(a), xp.asarray(a), xp.asarray(S), DT, fmin=0.5 * f_k, fmax=2.0 * f_k, use_gpu=backend.use_gpu
    )
    got = inner_product(
        xp.asarray(a),
        xp.asarray(a),
        xp.asarray(S_masked),
        DT,
        fmin=0.5 * f_k,
        fmax=2.0 * f_k,
        use_gpu=backend.use_gpu,
    )
    assert close(got, ref)

    # Empty frequency mask returns 0 cleanly (both inner_product and fisher_matrix)
    empty_mask = np.zeros(N // 2, dtype=bool)
    empty = inner_product(
        xp.asarray(a),
        xp.asarray(a),
        xp.asarray(S),
        DT,
        freq_mask=empty_mask,
        use_gpu=backend.use_gpu,
    )
    assert float(empty) == 0.0
    F_empty = fisher_matrix(
        [xp.asarray(a), xp.asarray(a)], xp.asarray(S), DT, freq_mask=empty_mask, use_gpu=backend.use_gpu
    )
    assert np.all(F_empty == 0.0)


def test_correlated_invalid_psd_matrices_are_rejected(backend):
    xp = backend.xp
    a = xp.asarray(random_channels(70, n_channels=2))
    S_ok = np.zeros((2, 2, N // 2), dtype=np.float64)
    S_ok[0, 0] = S0
    S_ok[1, 1] = S0

    # Non-square
    with pytest.raises(ValueError, match="square"):
        inner_product(a, a, xp.ones((2, 3, N // 2)), DT, use_gpu=backend.use_gpu)

    # Channel count mismatch (including a vs b mismatch and 1D complex with 2x2 matrix)
    with pytest.raises(ValueError, match="channels"):
        inner_product(a, a, xp.ones((3, 3, N // 2)), DT, use_gpu=backend.use_gpu)
    with pytest.raises(ValueError, match="channels"):
        inner_product(a, xp.asarray(random_channels(71, 3)), xp.asarray(S_ok), DT, use_gpu=backend.use_gpu)
    with pytest.raises(ValueError, match="channels"):
        inner_product(a[0] - 1j * a[1], a[0] - 1j * a[1], xp.asarray(S_ok), DT, use_gpu=backend.use_gpu)

    # Wrong frequency length
    with pytest.raises(ValueError, match="frequency length"):
        inner_product(a, a, xp.asarray(S_ok[:, :, :-1]), DT, use_gpu=backend.use_gpu)

    # Non-real diagonal
    S_imag_diag = S_ok.astype(np.complex128)
    S_imag_diag[0, 0, 5] = S0 * (1.0 + 0.1j)
    with pytest.raises(ValueError, match="must be real"):
        inner_product(a, a, xp.asarray(S_imag_diag), DT, use_gpu=backend.use_gpu)

    # Non-Hermitian
    S_nonherm = S_ok.copy()
    S_nonherm[0, 1] = 0.3 * S0
    with pytest.raises(ValueError, match="Hermitian"):
        inner_product(a, a, xp.asarray(S_nonherm), DT, use_gpu=backend.use_gpu)

    # Hermitian but not positive-definite (2x2 fast path and 4x4 Cholesky fallback)
    S_indef = S_ok.copy()
    S_indef[0, 1] = 1.5 * S0
    S_indef[1, 0] = 1.5 * S0
    with pytest.raises(ValueError, match="positive-definite"):
        inner_product(a, a, xp.asarray(S_indef), DT, use_gpu=backend.use_gpu)
    a4 = xp.asarray(random_channels(72, n_channels=4))
    S4_indef = np.eye(4)[:, :, None] * np.full((1, 1, N // 2), S0)
    S4_indef[0, 1] = 1.5 * S0
    S4_indef[1, 0] = 1.5 * S0
    with pytest.raises(ValueError, match="positive-definite"):
        inner_product(a4, a4, xp.asarray(S4_indef), DT, use_gpu=backend.use_gpu)

    # Non-positive diagonal
    S_neg = S_ok.copy()
    S_neg[1, 1, 10] = -S0
    with pytest.raises(ValueError, match="strictly positive"):
        inner_product(a, a, xp.asarray(S_neg), DT, use_gpu=backend.use_gpu)

    # 4D array
    with pytest.raises(ValueError, match="1D, 2D"):
        inner_product(a, a, xp.ones((2, 2, 2, N // 2)), DT, use_gpu=backend.use_gpu)
