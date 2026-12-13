"""Noise-weighted inner products and quantities derived from them.

The inner product of two time series is computed in two stages:
`fourier_coefficients` transforms each time series (the expensive step, one
FFT per channel), and `inner_product_fd` combines two sets of coefficients
(an element-wise product and a sum). `inner_product` runs both stages; when
the same time series enters several inner products, as in a Fisher matrix,
its coefficients are computed once and reused.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    import cupy as cp
    import cupyx
except ImportError:
    cp = None
    cupyx = None


@dataclass
class FourierCoefficients:
    """Fourier coefficients of a time series, as returned by `fourier_coefficients`.

    Attributes:
        values: the coefficients dt * rfft(window * a) at the kept positive
            frequencies, shape (N_channels, n_freq). For a complex input
            (h+ - i hx), a pair (plus, cross) of such arrays, the transforms
            of its real and imaginary parts.
        df (float): frequency resolution 1 / (N dt) of the time series.
        freq_mask (np.ndarray of bool): which positive frequencies (without
            f = 0) are kept.
    """

    values: Any
    df: float
    freq_mask: np.ndarray


def _frequency_mask(N, dt, fmin, fmax, freq_mask, use_gpu):
    """Mask over the positive frequencies (without f = 0) of a length-N series."""
    if freq_mask is not None:
        # assume the f = 0 component is already stripped
        return freq_mask

    xp = cp if use_gpu else np
    freq = xp.fft.rfftfreq(N) / dt
    if use_gpu and hasattr(freq, "get"):
        freq = freq.get()

    freq_mask = np.full(len(freq), True, dtype=bool)
    if fmin is not None:
        freq_mask &= freq > fmin
    if fmax is not None:
        freq_mask &= freq < fmax
    return freq_mask[1:]  # skip f = 0


def fourier_coefficients(
    a,
    dt,
    window=None,
    fmin=None,
    fmax=None,
    freq_mask=None,
    use_gpu=False,
):
    """
    Fourier coefficients of a time series, for use in `inner_product_fd`.

    Computes a_c(f) = dt * rfft(window * a_c), the discrete approximation of
    the continuous Fourier transform of each channel c, at the positive
    frequencies np.fft.rfftfreq(N, dt)[1:] selected by fmin, fmax or freq_mask.
    A complex input is read as h+ - i hx, and its real and imaginary parts are
    transformed separately.

    Args:
        a (array): time series, shape (N_channels, N) or (N,).
        dt, window, fmin, fmax, freq_mask, use_gpu: as in `inner_product`.

    Returns:
        FourierCoefficients: the coefficients, with the frequency resolution
        and mask they were computed with.
    """
    xp = cp if use_gpu else np

    a = xp.atleast_2d(a)
    N = a.shape[1]
    df = (N * dt) ** -1
    freq_mask = _frequency_mask(N, dt, fmin, fmax, freq_mask, use_gpu)

    if window is not None:
        a = a * xp.atleast_2d(xp.asarray(window))

    def transform(x):
        return (dt * xp.fft.rfft(x, axis=-1)[:, 1:])[:, freq_mask]

    if xp.iscomplexobj(a):
        values = (transform(a.real), transform(a.imag))
    else:
        values = transform(a)
    return FourierCoefficients(values, df, freq_mask)


@dataclass(frozen=True)
class _PreparedPSD:
    """Validated PSD or CSD whitening factor for a fixed frequency mask."""

    kind: str  # "diag", "tri" (lower-triangular M for N_ch <= 3), or "cholesky"
    payload: Any
    n_channels: int
    freq_mask: np.ndarray


def _n_channels(coeff):
    arr = coeff.values[0] if isinstance(coeff.values, tuple) else coeff.values
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D Fourier coefficients, got shape {arr.shape}.")
    return arr.shape[0]


def _check_compatible(a_f, b_f):
    if a_f.df != b_f.df or not np.array_equal(a_f.freq_mask, b_f.freq_mask):
        raise ValueError(
            "The Fourier coefficients were computed on different frequency grids."
        )
    if isinstance(a_f.values, tuple) != isinstance(b_f.values, tuple):
        raise ValueError(
            "Cannot combine the coefficients of a complex and a real time series."
        )
    n_a, n_b = _n_channels(a_f), _n_channels(b_f)
    if n_a != n_b:
        raise ValueError(
            f"Inputs have different numbers of channels ({n_a} vs {n_b})."
        )


def _first_bad_bin(bad_mask):
    idx = np.flatnonzero(bad_mask.get() if hasattr(bad_mask, "get") else bad_mask)
    return int(idx[0])


def _cholesky_whitening_small(S_tilde, inv_d, xp):
    """Closed-form lower whitening matrix M = L^{-1} D^{-1} for N_ch <= 3."""
    n_ch = S_tilde.shape[0]
    if n_ch == 1:
        return (inv_d[0],)

    l10 = S_tilde[1, 0]
    p1 = 1.0 - (l10.real**2 + l10.imag**2)
    bad = p1 <= 0.0
    if bool(xp.any(bad)):
        raise ValueError(
            "3D PSD matrix is not positive-definite "
            f"(first failing kept frequency bin: {_first_bad_bin(bad)})."
        )
    l11 = xp.sqrt(p1)
    i11 = 1.0 / l11
    i10 = -l10 * i11

    if n_ch == 2:
        return (inv_d[0], i10 * inv_d[0], i11 * inv_d[1])

    l20 = S_tilde[2, 0]
    l21 = (S_tilde[2, 1] - l20 * l10.conj()) * i11
    p2 = 1.0 - (l20.real**2 + l20.imag**2) - (l21.real**2 + l21.imag**2)
    bad = p2 <= 0.0
    if bool(xp.any(bad)):
        raise ValueError(
            "3D PSD matrix is not positive-definite "
            f"(first failing kept frequency bin: {_first_bad_bin(bad)})."
        )
    i22 = 1.0 / xp.sqrt(p2)
    i21 = -l21 * i11 * i22
    i20 = (-l20 - l21 * i10) * i22
    return (
        inv_d[0],
        i10 * inv_d[0],
        i11 * inv_d[1],
        i20 * inv_d[0],
        i21 * inv_d[1],
        i22 * inv_d[2],
    )


def _prepare_psd(PSD, freq_mask, n_channels, xp):
    """Return a `_PreparedPSD` for a 1D/2D PSD or 3D Hermitian PD CSD matrix."""
    if isinstance(PSD, _PreparedPSD):
        if PSD.n_channels == n_channels and np.array_equal(PSD.freq_mask, freq_mask):
            return PSD
        raise ValueError("Prepared PSD does not match channel count or frequency mask.")

    PSD = xp.asarray(PSD)
    if PSD.ndim <= 2:
        PSD = xp.atleast_2d(PSD)
        if PSD.shape[0] not in (1, n_channels):
            raise ValueError(
                f"2D PSD has {PSD.shape[0]} channels, expected 1 or {n_channels}."
            )
        if PSD.shape[1] != len(freq_mask):
            raise ValueError(
                f"PSD length {PSD.shape[1]} does not match frequency grid "
                f"length {len(freq_mask)}."
            )
        return _PreparedPSD("diag", PSD[:, freq_mask], n_channels, freq_mask)

    if PSD.ndim != 3:
        raise ValueError(
            "PSD must be 1D, 2D (N_channels, N_freq), or 3D "
            f"(N_channels, N_channels, N_freq); got shape {PSD.shape}."
        )
    if PSD.shape[0] != PSD.shape[1]:
        raise ValueError(
            f"3D PSD matrix must be square in its first two axes; got {PSD.shape}."
        )
    if PSD.shape[0] != n_channels:
        raise ValueError(
            f"3D PSD matrix has {PSD.shape[0]} channels, but input has {n_channels}."
        )
    if PSD.shape[2] != len(freq_mask):
        raise ValueError(
            f"3D PSD matrix frequency length {PSD.shape[2]} does not match "
            f"frequency grid length {len(freq_mask)}."
        )

    S = PSD[:, :, freq_mask]  # (N_ch, N_ch, n_kept)
    if S.shape[2] == 0:
        return _PreparedPSD("tri", None, n_channels, freq_mask)

    diag = xp.diagonal(S, axis1=0, axis2=1).T  # (N_ch, n_kept)
    if xp.iscomplexobj(diag) and not bool(
        xp.all(xp.abs(diag.imag) <= 1e-10 * xp.abs(diag.real))
    ):
        raise ValueError("3D PSD matrix diagonal entries must be real.")
    diag_real = diag.real
    bad_diag = xp.any(diag_real <= 0.0, axis=0)
    if bool(xp.any(bad_diag)):
        raise ValueError(
            "3D PSD matrix diagonal entries must be strictly positive "
            f"(first failing kept frequency bin: {_first_bad_bin(bad_diag)})."
        )

    inv_d = 1.0 / xp.sqrt(diag_real)  # (N_ch, n_kept)
    S_tilde = S * inv_d[:, None, :] * inv_d[None, :, :]
    for i in range(n_channels):
        for j in range(i + 1, n_channels):
            if not bool(
                xp.allclose(S_tilde[i, j], S_tilde[j, i].conj(), rtol=1e-8, atol=1e-10)
            ):
                raise ValueError(
                    "3D PSD matrix must be Hermitian at every kept frequency."
                )

    if n_channels <= 3:
        M = _cholesky_whitening_small(S_tilde, inv_d, xp)
        return _PreparedPSD("tri", M, n_channels, freq_mask)

    S_f = xp.moveaxis(S_tilde, -1, 0)  # (n_kept, N_ch, N_ch)
    try:
        if cp is not None and xp is cp:
            with cupyx.errstate(linalg="raise"):
                L = xp.linalg.cholesky(S_f)
        else:
            L = xp.linalg.cholesky(S_f)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "3D PSD matrix must be Hermitian positive-definite at every kept frequency."
        ) from exc
    if not bool(xp.all(xp.isfinite(L))):
        raise ValueError(
            "3D PSD matrix must be Hermitian positive-definite at every kept frequency."
        )
    return _PreparedPSD("cholesky", (L, inv_d.T), n_channels, freq_mask)


def _solve_batch(A, b_mat, xp):
    """Solve A @ x = b_mat along a leading frequency batch axis."""
    if xp.iscomplexobj(A):
        return xp.linalg.solve(A, b_mat[..., None])[..., 0]
    rhs = xp.stack([b_mat.real, b_mat.imag], axis=-1)
    sol = xp.linalg.solve(A, rhs)
    return sol[..., 0] + 1j * sol[..., 1]


def _whiten_tri(M, arr, xp):
    """Apply closed-form lower whitening matrix M (N_ch <= 3) to arr (N_ch, n_kept)."""
    if M is None:
        return xp.zeros_like(arr)
    n_ch = arr.shape[0]
    if n_ch == 1:
        return (M[0] * arr[0])[None, :]
    if n_ch == 2:
        m00, m10, m11 = M
        return xp.stack((m00 * arr[0], m10 * arr[0] + m11 * arr[1]), axis=0)
    m00, m10, m11, m20, m21, m22 = M
    return xp.stack(
        (
            m00 * arr[0],
            m10 * arr[0] + m11 * arr[1],
            m20 * arr[0] + m21 * arr[1] + m22 * arr[2],
        ),
        axis=0,
    )


def _apply_inv_tri(M, arr, xp):
    """Apply S^{-1} = M^H M to arr (N_ch, n_kept) for N_ch <= 3."""
    if M is None:
        return xp.zeros_like(arr)
    n_ch = arr.shape[0]
    if n_ch == 1:
        m00 = M[0]
        return ((m00 * m00) * arr[0])[None, :]
    if n_ch == 2:
        m00, m10, m11 = M
        y0 = m00 * arr[0]
        y1 = m10 * arr[0] + m11 * arr[1]
        return xp.stack((m00 * y0 + m10.conj() * y1, m11 * y1), axis=0)
    m00, m10, m11, m20, m21, m22 = M
    y0 = m00 * arr[0]
    y1 = m10 * arr[0] + m11 * arr[1]
    y2 = m20 * arr[0] + m21 * arr[1] + m22 * arr[2]
    return xp.stack(
        (
            m00 * y0 + m10.conj() * y1 + m20.conj() * y2,
            m11 * y1 + m21.conj() * y2,
            m22 * y2,
        ),
        axis=0,
    )


def _whiten_array(prepared, arr, xp):
    if prepared.kind == "tri":
        return _whiten_tri(prepared.payload, arr, xp)
    L, inv_d = prepared.payload
    return _solve_batch(L, arr.T * inv_d, xp).T


def _apply_inv_array(prepared, arr, xp):
    if prepared.kind == "tri":
        return _apply_inv_tri(prepared.payload, arr, xp)
    L, inv_d = prepared.payload
    y = _solve_batch(L, arr.T * inv_d, xp)
    x_tilde = _solve_batch(xp.swapaxes(L, -1, -2).conj(), y, xp)
    return (x_tilde * inv_d).T


def _whiten_coeff(prepared, coeff, xp):
    if isinstance(coeff.values, tuple):
        return (
            _whiten_array(prepared, coeff.values[0], xp),
            _whiten_array(prepared, coeff.values[1], xp),
        )
    return _whiten_array(prepared, coeff.values, xp)


def _apply_inv_coeff(prepared, coeff, xp):
    if isinstance(coeff.values, tuple):
        return (
            _apply_inv_array(prepared, coeff.values[0], xp),
            _apply_inv_array(prepared, coeff.values[1], xp),
        )
    return _apply_inv_array(prepared, coeff.values, xp)


def _norm_sq(values, df, use_gpu):
    if isinstance(values, tuple):
        p, c = values
        res = 4 * df * (p.real**2 + p.imag**2 + c.real**2 + c.imag**2).sum()
    else:
        res = 4 * df * (values.real**2 + values.imag**2).sum()
    return res.get() if use_gpu else res


def _contract_values(a_values, b_values, df, use_gpu):
    if isinstance(a_values, tuple):
        a_plus, a_cross = a_values
        b_plus, b_cross = b_values
        res = 4 * df * ((a_plus.conj() * b_plus + a_cross.conj() * b_cross).real).sum()
    else:
        res = 4 * df * (a_values.conj() * b_values).real.sum()
    return res.get() if use_gpu else res


def _inner_product_prepared(a_f, b_f, prepared, xp, use_gpu):
    df = a_f.df
    if prepared.kind == "diag":
        psd_masked = prepared.payload
        if isinstance(a_f.values, tuple):
            a_p, a_c = a_f.values
            b_p, b_c = b_f.values
            res = 4 * df * (
                (a_p.conj() * b_p + a_c * b_c.conj()).real / psd_masked
            ).sum()
        else:
            res = 4 * df * ((a_f.values.conj() * b_f.values).real / psd_masked).sum()
        return res.get() if use_gpu else res

    y_a = _whiten_coeff(prepared, a_f, xp)
    if a_f is b_f:
        return _norm_sq(y_a, df, use_gpu)
    y_b = _whiten_coeff(prepared, b_f, xp)
    return _contract_values(y_a, y_b, df, use_gpu)


def inner_product_fd(a_f, b_f, PSD, use_gpu=False):
    """
    Noise-weighted inner product from two sets of Fourier coefficients.

    Computes ``(a|b) = 4 df Re sum_f a^H(f) S^{-1}(f) b(f)``, where `S(f)` is
    diagonal for 1D/2D `PSD` or a Hermitian positive-definite CSD matrix of
    shape ``(N_channels, N_channels, N_freq)`` obeying
    ``<n_i(f) n_j*(f')> = (1/2) S_ij(f) delta(f - f')``.

    Args:
        a_f, b_f (FourierCoefficients): coefficients on the same frequency grid.
        PSD (array or list): 1D/2D one-sided PSD or 3D CSD matrix, as in
            `inner_product`.
        use_gpu (bool, optional): coefficients are CuPy arrays. Default False.

    Returns:
        float: the inner product.
    """
    _check_compatible(a_f, b_f)
    xp = cp if use_gpu else np
    prepared = _prepare_psd(PSD, a_f.freq_mask, _n_channels(a_f), xp)
    return _inner_product_prepared(a_f, b_f, prepared, xp, use_gpu)


def inner_product(
    a,
    b,
    PSD,
    dt,
    window=None,
    fmin=None,
    fmax=None,
    freq_mask=None,
    normalize=False,
    use_gpu=False,
):
    """
    Noise-weighted inner product (a|b) of two time series, summed over channels.

    Computes ``(a|b) = 4 df Re sum_f a^H(f) S^{-1}(f) b(f)`` over positive
    rfft frequencies (excluding f = 0), with ``a_c(f) = dt * rfft(a_c)`` and
    ``df = 1 / (N dt)``. `S(f)` is diagonal for 1D/2D `PSD` or a full
    Hermitian positive-definite CSD matrix for 3D `PSD` obeying
    ``<n_i(f) n_j*(f')> = (1/2) S_ij(f) delta(f - f')``.

    A complex input is read as h+ - i hx, with its real and imaginary parts
    treated as separate channels sharing that row's PSD.

    Args:
        a, b (array): time series, shape (N_channels, N) or (N,).
        PSD (array or list): one-sided PSD evaluated at
            ``np.fft.rfftfreq(N, dt)[1:]``, shape ``(N // 2,)`` or
            ``(N_channels, N // 2)``, or 3D CSD matrix
            ``(N_channels, N_channels, N // 2)``.
        dt (float): sampling interval in seconds.
        window (array, optional): time-domain window before the FFT.
        fmin, fmax (float, optional): frequency band limits (Hz).
        freq_mask (array of bool, optional): mask over positive frequencies
            (excluding f = 0); overrides fmin and fmax.
        normalize (bool, optional): return overlap ``(a|b) / sqrt((a|a)(b|b))``.
        use_gpu (bool, optional): inputs are CuPy arrays. Default False.

    Returns:
        float: the inner product (or overlap if `normalize` is True).
    """
    xp = cp if use_gpu else np
    same = b is a

    # a complex `a` makes the inner product split both inputs into h+ and hx
    if xp.iscomplexobj(a) and not xp.iscomplexobj(b):
        b = xp.asarray(b).astype(complex)

    a_f = fourier_coefficients(a, dt, window, fmin, fmax, freq_mask, use_gpu)
    b_f = a_f if same else fourier_coefficients(b, dt, window, fmin, fmax, freq_mask, use_gpu)
    if not same:
        _check_compatible(a_f, b_f)

    prepared = _prepare_psd(PSD, a_f.freq_mask, _n_channels(a_f), xp)
    if prepared.kind == "diag":
        inner_prod = _inner_product_prepared(a_f, b_f, prepared, xp, use_gpu)
        if normalize:
            den1 = inner_prod if same else _inner_product_prepared(a_f, a_f, prepared, xp, use_gpu)
            den2 = den1 if same else _inner_product_prepared(b_f, b_f, prepared, xp, use_gpu)
            return inner_prod / np.sqrt(den1 * den2)
        return inner_prod

    y_a = _whiten_coeff(prepared, a_f, xp)
    if same:
        inner_prod = _norm_sq(y_a, a_f.df, use_gpu)
        return 1.0 if normalize else inner_prod
    y_b = _whiten_coeff(prepared, b_f, xp)
    inner_prod = _contract_values(y_a, y_b, a_f.df, use_gpu)
    if normalize:
        den1 = _norm_sq(y_a, a_f.df, use_gpu)
        den2 = _norm_sq(y_b, b_f.df, use_gpu)
        return inner_prod / np.sqrt(den1 * den2)
    return inner_prod


def fisher_matrix_from_coefficients(coefficients, PSD, use_gpu=False):
    """
    Fisher matrix F_ij = (dh/dx_i | dh/dx_j) from the Fourier coefficients of
    the waveform derivatives.

    Args:
        coefficients (sequence of FourierCoefficients): coefficients of the
            derivative with respect to each parameter.
        PSD, use_gpu: as in `inner_product_fd`.

    Returns:
        np.ndarray: the symmetric Fisher matrix, shape (N_params, N_params).
    """
    npar = len(coefficients)
    Fisher = np.zeros((npar, npar), dtype=np.float64)
    if npar == 0:
        return Fisher

    ref = coefficients[0]
    for coeff in coefficients[1:]:
        _check_compatible(ref, coeff)

    xp = cp if use_gpu else np
    prepared = _prepare_psd(PSD, ref.freq_mask, _n_channels(ref), xp)

    if prepared.kind == "diag":
        for i in range(npar):
            for j in range(i, npar):
                Fisher[i, j] = np.float64(
                    np.real(
                        _inner_product_prepared(
                            coefficients[i], coefficients[j], prepared, xp, use_gpu
                        )
                    )
                )
                Fisher[j, i] = Fisher[i, j]
        return Fisher

    df = ref.df
    for j in range(npar):
        w_j = _apply_inv_coeff(prepared, coefficients[j], xp)
        for i in range(j + 1):
            Fisher[i, j] = np.float64(
                np.real(_contract_values(coefficients[i].values, w_j, df, use_gpu))
            )
            Fisher[j, i] = Fisher[i, j]
    return Fisher


def fisher_matrix(
    derivatives,
    PSD,
    dt,
    window=None,
    fmin=None,
    fmax=None,
    freq_mask=None,
    use_gpu=False,
):
    """
    Fisher matrix from waveform derivatives, F_ij = (dh/dx_i | dh/dx_j).

    Each derivative is Fourier transformed once, see
    `fisher_matrix_from_coefficients`.

    Args:
        derivatives (sequence of arrays): derivative of the waveform with
            respect to each parameter, each of shape (N_channels, N).
        PSD, dt, window, fmin, fmax, freq_mask, use_gpu: as in `inner_product`.

    Returns:
        np.ndarray: the symmetric Fisher matrix, shape (N_params, N_params).
    """
    coefficients = [
        fourier_coefficients(d, dt, window, fmin, fmax, freq_mask, use_gpu)
        for d in derivatives
    ]
    return fisher_matrix_from_coefficients(coefficients, PSD, use_gpu)


def check_fisher(Fisher, param_names, rtol=1e-12, component_tol=0.1):
    """
    Find the degeneracies of a Fisher matrix, without modifying it.

    The matrix is first normalized by its diagonal, C_ij = F_ij / sqrt(F_ii F_jj),
    so that the result does not depend on the units of the parameters. An
    eigenvalue of C below `rtol` times the largest one marks a combination of
    parameters that the data cannot constrain; the parameters with an
    eigenvector component above `component_tol` are reported as degenerate. A
    parameter with F_ii = 0 has no effect on the waveform at all.

    Args:
        Fisher (np.ndarray): Fisher matrix, shape (N_params, N_params).
        param_names (list of str): names of the parameters, in matrix order.
        rtol (float): relative eigenvalue threshold. Default 1e-12.
        component_tol (float): eigenvector component threshold. Default 0.1.

    Returns:
        dict: with the keys

        - "no_effect" (list of str): parameters with F_ii = 0.
        - "degenerate" (list of (list of str, float)): for each unconstrained
          combination, the parameters involved and the relative eigenvalue.
        - "positive_definite" (bool): True if the matrix is invertible and
          positive definite.
        - "negative" (bool): True if the matrix has an eigenvalue below -rtol
          (relative), i.e. is not positive semi-definite.
    """
    Fisher = np.asarray(Fisher, dtype=np.float64)
    names = np.asarray(param_names)
    diag = np.diag(Fisher)

    no_effect = [str(n) for n in names[diag == 0.0]]
    keep = diag > 0.0
    scale = 1.0 / np.sqrt(diag[keep])
    C = Fisher[np.ix_(keep, keep)] * np.outer(scale, scale)

    degenerate = []
    negative = bool((diag < 0.0).any())
    if C.size:
        eigvals, eigvecs = np.linalg.eigh(C)
        rel = eigvals / eigvals.max()
        negative = negative or bool((rel < -rtol).any())
        for k in np.where(np.abs(rel) < rtol)[0]:
            involved = [
                str(n) for n in names[keep][np.abs(eigvecs[:, k]) > component_tol]
            ]
            degenerate.append((involved, float(rel[k])))

    return {
        "no_effect": no_effect,
        "degenerate": degenerate,
        "positive_definite": not (no_effect or degenerate or negative),
        "negative": negative,
    }


def optimal_snr(waveform, PSD, dt, window=None, fmin=None, fmax=None, freq_mask=None, use_gpu=False):
    """
    Optimal signal-to-noise ratio of a waveform, sqrt((h|h)).

    Args:
        waveform (array): the signal h, shape (N_channels, N) or (N,).
        PSD, dt, window, fmin, fmax, freq_mask, use_gpu: as in `inner_product`.

    Returns:
        float: the optimal SNR, summed in quadrature over the channels.
    """

    return np.sqrt(
        inner_product(
            waveform,
            waveform,
            PSD,
            dt,
            window=window,
            fmin=fmin,
            fmax=fmax,
            freq_mask=freq_mask,
            use_gpu=use_gpu,
        )
    )
