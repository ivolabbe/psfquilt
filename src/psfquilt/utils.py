"""PSF profiles, matching kernels and WCS helpers, cut from mophongo/utils.py at 5cca27e."""

from __future__ import annotations

import logging

import numpy as np
import cv2
from scipy.ndimage import shift
from scipy.signal import fftconvolve as _scipy_fftconvolve
from astropy.io import fits
from astropy.wcs import WCS
from photutils.centroids import centroid_quadratic, centroid_com
from photutils.psf import matching

logger = logging.getLogger(__name__)


# model based stuff
def elliptical_moffat(
    y: np.ndarray,
    x: np.ndarray,
    amplitude: float,
    fwhm_x: float,
    fwhm_y: float,
    beta: float,
    theta: float,
    x0: float,
    y0: float,
) -> np.ndarray:
    """Return an elliptical Moffat profile evaluated on ``x`` and ``y`` grids."""
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    xr = (x - x0) * cos_t + (y - y0) * sin_t
    yr = -(x - x0) * sin_t + (y - y0) * cos_t
    factor = 2 ** (1 / beta) - 1
    alpha_x = fwhm_x / (2 * np.sqrt(factor))
    alpha_y = fwhm_y / (2 * np.sqrt(factor))
    r2 = (xr / alpha_x) ** 2 + (yr / alpha_y) ** 2
    return amplitude * (1 + r2) ** (-beta)


def elliptical_gaussian(
    y: np.ndarray,
    x: np.ndarray,
    amplitude: float,
    fwhm_x: float,
    fwhm_y: float,
    theta: float,
    x0: float,
    y0: float,
) -> np.ndarray:
    """Return an elliptical Gaussian profile evaluated on ``x`` and ``y`` grids."""
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    xr = (x - x0) * cos_t + (y - y0) * sin_t
    yr = -(x - x0) * sin_t + (y - y0) * cos_t
    sigma_x = fwhm_x / (2 * np.sqrt(2 * np.log(2)))
    sigma_y = fwhm_y / (2 * np.sqrt(2 * np.log(2)))
    r2 = (xr / sigma_x) ** 2 + (yr / sigma_y) ** 2
    return amplitude * np.exp(-0.5 * r2)


def moffat(
    size: int | tuple[int, int],
    fwhm_x: float,
    fwhm_y: float,
    beta: float,
    theta: float = 0.0,
    x0: float | None = None,
    y0: float | None = None,
    flux: float = 1.0,
) -> np.ndarray:
    """Return a 2-D elliptical Moffat PSF with specified total flux."""
    if isinstance(size, int):
        ny = nx = size
    else:
        ny, nx = size

    y, x = np.mgrid[:ny, :nx]
    cy = (ny - 1) / 2
    cx = (nx - 1) / 2
    if x0 is None:
        x0 = cx
    if y0 is None:
        y0 = cy

    # Convert flux to amplitude analytically
    # For a Moffat profile: flux = amplitude * pi * alpha_x * alpha_y / (beta - 1)
    # where alpha = fwhm / (2 * sqrt(2^(1/beta) - 1))
    factor = 2 ** (1 / beta) - 1
    alpha_x = fwhm_x / (2 * np.sqrt(factor))
    alpha_y = fwhm_y / (2 * np.sqrt(factor))
    amplitude = flux * (beta - 1) / (np.pi * alpha_x * alpha_y)

    psf = elliptical_moffat(
        y,
        x,
        amplitude,
        fwhm_x,
        fwhm_y,
        beta,
        theta,
        x0,
        y0,
    )
    return psf


def gaussian(
    size: int | tuple[int, int],
    fwhm_x: float | None = None,
    fwhm_y: float | None = None,
    fwhm: float | None = None,
    theta: float = 0.0,
    x0: float | None = None,
    y0: float | None = None,
    flux: float = 1.0,
) -> np.ndarray:
    """Return a 2-D elliptical Gaussian PSF with specified total flux."""
    if isinstance(size, int):
        ny = nx = size
    else:
        ny, nx = size

    if fwhm is not None:
        if isinstance(fwhm, (list, tuple, np.ndarray)) and len(fwhm) == 2:
            fwhm_x, fwhm_y = fwhm
        else:
            fwhm_x = fwhm_y = fwhm

    y, x = np.mgrid[:ny, :nx]
    cy = (ny - 1) / 2
    cx = (nx - 1) / 2
    if x0 is None:
        x0 = cx
    if y0 is None:
        y0 = cy

    # Convert flux to amplitude analytically
    # For a Gaussian profile: flux = amplitude * 2 * pi * sigma_x * sigma_y
    # where sigma = fwhm / (2 * sqrt(2 * ln(2)))
    sigma_x = fwhm_x / (2 * np.sqrt(2 * np.log(2)))
    sigma_y = fwhm_y / (2 * np.sqrt(2 * np.log(2)))
    amplitude = flux / (2 * np.pi * sigma_x * sigma_y)

    psf = elliptical_gaussian(
        y,
        x,
        amplitude,
        fwhm_x,
        fwhm_y,
        theta,
        x0,
        y0,
    )
    return psf


def pad_to_shape(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Pad array with zeros to center it in the target shape."""
    py = (shape[0] - arr.shape[0]) // 2
    px = (shape[1] - arr.shape[1]) // 2
    return np.pad(arr, ((py, shape[0] - arr.shape[0] - py), (px, shape[1] - arr.shape[1] - px)))


def fftconvolve(
    image: np.ndarray,
    kernel: np.ndarray,
    *,
    mode: str = "same",
) -> np.ndarray:
    """Convolve using Mophongo's centered-kernel convention.

    For ``mode="same"``, this avoids ``scipy.signal.fftconvolve(...,
    mode="same")`` because SciPy's generic central crop is offset by one pixel
    for even-sized kernels relative to the centered-kernel convention used by
    Mophongo's matching kernels.  Cropping the full convolution from
    ``kernel.shape // 2`` keeps odd and even kernels on the same convention.

    Parameters
    ----------
    image : np.ndarray
        Image or PSF to convolve.
    kernel : np.ndarray
        Centered convolution kernel.
    mode : {"same", "full"}
        Output shape. ``"same"`` returns an image-sized centered crop.
        ``"full"`` returns the complete true convolution.

    Returns
    -------
    np.ndarray
        Convolved image.
    """
    image = np.asarray(image)
    kernel = np.asarray(kernel)
    full = _scipy_fftconvolve(image, kernel, mode="full")
    if mode == "full":
        return full
    if mode != "same":
        raise ValueError(f"mode must be 'same' or 'full', got {mode!r}")
    y0 = kernel.shape[0] // 2
    x0 = kernel.shape[1] // 2
    return full[y0 : y0 + image.shape[0], x0 : x0 + image.shape[1]]


def resize_flux_conserving_inter_cubic(image: np.ndarray, factor: float) -> np.ndarray:
    """Resize an image with OpenCV cubic interpolation and conserve total flux.

    This uses the same pixel-extent convention as Mophongo's nested block
    grids.  Integer 80 -> 40 or 160 -> 40 upsampling therefore stays registered
    with the block-sum convention while avoiding the centroid offsets from
    SciPy's default zoom coordinates.
    """
    if factor <= 0:
        raise ValueError(f"resize factor must be positive, got {factor!r}")
    image = np.asarray(image, dtype=np.float32)
    ny, nx = image.shape
    out_ny = max(1, int(round(ny * factor)))
    out_nx = max(1, int(round(nx * factor)))
    resized = cv2.resize(
        image,
        dsize=(out_nx, out_ny),
        fx=0.0,
        fy=0.0,
        interpolation=cv2.INTER_CUBIC,
    )
    return resized.astype(np.float64, copy=False) / float(factor * factor)


def _create_matching_kernel_no_normalize(
    source_psf: np.ndarray,
    target_psf: np.ndarray,
    *,
    window: object | None = None,
) -> np.ndarray:
    """Create a Fourier-ratio PSF matching kernel without flux normalization."""
    # float64 for the inversion itself. PSF stamps are stored float32 (they
    # are large and many), and numpy.fft preserves single precision, so
    # without this upcast the whole deconvolution runs in complex64 -- and
    # this is the one genuinely ill-conditioned step in the pipeline: it
    # divides by an OTF that falls to zero at high frequency, so input
    # rounding is amplified by exactly the factor the regularisation is
    # there to bound. The returned kernel is cast back to the stamp width
    # by the caller; only the solve needs the extra digits.
    source_psf = np.asarray(source_psf, dtype=np.float64)
    target_psf = np.asarray(target_psf, dtype=np.float64)
    source_otf = np.fft.fftshift(np.fft.fft2(source_psf))
    target_otf = np.fft.fftshift(np.fft.fft2(target_psf))
    good = np.abs(source_otf) > (np.finfo(float).eps * np.nanmax(np.abs(source_otf)))
    ratio = np.zeros_like(target_otf, dtype=complex)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio[good] = target_otf[good] / source_otf[good]
    if window is not None:
        ratio *= window(target_psf.shape)
    return np.real(np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(ratio))))


def _matching_kernel_tikhonov(
    source_psf: np.ndarray,
    target_psf: np.ndarray,
    *,
    reg: float = 1e-3,
) -> np.ndarray:
    """Tikhonov-regularized Fourier inversion ``K = conj(H_hi)*H_lo / (|H_hi|^2 + lambda)``.

    ``reg`` is scaled by ``max(|H_hi|^2)`` so the parameter is dimensionless
    and easily comparable across PSF pairs.
    """
    # float64 for the inversion itself. PSF stamps are stored float32 (they
    # are large and many), and numpy.fft preserves single precision, so
    # without this upcast the whole deconvolution runs in complex64 -- and
    # this is the one genuinely ill-conditioned step in the pipeline: it
    # divides by an OTF that falls to zero at high frequency, so input
    # rounding is amplified by exactly the factor the regularisation is
    # there to bound. The returned kernel is cast back to the stamp width
    # by the caller; only the solve needs the extra digits.
    source_psf = np.asarray(source_psf, dtype=np.float64)
    target_psf = np.asarray(target_psf, dtype=np.float64)
    source_otf = np.fft.fftshift(np.fft.fft2(source_psf))
    target_otf = np.fft.fftshift(np.fft.fft2(target_psf))
    h2 = np.abs(source_otf) ** 2
    lam = float(reg) * float(np.max(h2))
    filt = np.conj(source_otf) * target_otf / (h2 + lam)
    return np.real(np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(filt))))


def _matching_kernel_wiener(
    source_psf: np.ndarray,
    target_psf: np.ndarray,
    *,
    reg: float = 1e-3,
    signal_psd: np.ndarray | None = None,
) -> np.ndarray:
    """Wiener-regularized Fourier inversion.

    ``K = conj(H_hi) P_xx H_lo / (|H_hi|^2 P_xx + lambda * max(|H_hi|^2 P_xx))``.

    With the default flat ``signal_psd`` this is mathematically identical to
    Tikhonov; the path is kept so callers can pass an explicit Wiener prior
    (e.g. ``|H_lo|^2`` or a 1/f spectrum).
    """
    # float64 for the inversion itself. PSF stamps are stored float32 (they
    # are large and many), and numpy.fft preserves single precision, so
    # without this upcast the whole deconvolution runs in complex64 -- and
    # this is the one genuinely ill-conditioned step in the pipeline: it
    # divides by an OTF that falls to zero at high frequency, so input
    # rounding is amplified by exactly the factor the regularisation is
    # there to bound. The returned kernel is cast back to the stamp width
    # by the caller; only the solve needs the extra digits.
    source_psf = np.asarray(source_psf, dtype=np.float64)
    target_psf = np.asarray(target_psf, dtype=np.float64)
    source_otf = np.fft.fftshift(np.fft.fft2(source_psf))
    target_otf = np.fft.fftshift(np.fft.fft2(target_psf))
    if signal_psd is None:
        signal_psd = np.ones(source_otf.shape, dtype=float)
    else:
        signal_psd = np.asarray(signal_psd, dtype=float)
    h2 = np.abs(source_otf) ** 2
    num = np.conj(source_otf) * signal_psd * target_otf
    den_base = h2 * signal_psd
    lam = float(reg) * float(np.max(den_base))
    filt = num / (den_base + lam)
    return np.real(np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(filt))))


def _pad_to_multiple(arr: np.ndarray, factor: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Zero-pad ``arr`` so each axis is a multiple of ``factor``.

    Pad widths are chosen so the input's array center ``N // 2`` is preserved
    at the padded array's center ``N_pad // 2``.  Without this constraint
    asymmetric padding (e.g. 121 -> 128 with top=3, bot=4) introduces a
    half-pixel shift relative to ``np.fft`` conventions that survives the
    wavelet round-trip and appears as a dipole in residuals.
    """
    ny, nx = arr.shape
    ny_pad = ((ny + factor - 1) // factor) * factor
    nx_pad = ((nx + factor - 1) // factor) * factor
    top = (ny_pad // 2) - (ny // 2)
    bot = ny_pad - ny - top
    left = (nx_pad // 2) - (nx // 2)
    right = nx_pad - nx - left
    padded = np.pad(arr, ((top, bot), (left, right)), mode="constant")
    return padded, (top, bot, left, right)


def _unpad(arr: np.ndarray, pads: tuple[int, int, int, int]) -> np.ndarray:
    top, bot, left, right = pads
    ny, nx = arr.shape
    return arr[top : ny - bot if bot > 0 else ny, left : nx - right if right > 0 else nx]


def _matching_kernel_forward(
    source_psf: np.ndarray,
    target_psf: np.ndarray,
    *,
    reg: float = 1e-3,
    wavelet: str = "db4",
    levels: int = 3,
    threshold_factor: float = 3.0,
    noise_sigma: float | None = None,
    apply_wavelet_wiener: bool = True,
) -> np.ndarray:
    """ForWaRD (Fourier+wavelet regularized deconvolution) matching kernel.

    Reference
    ---------
    Neelamani, Choi, Baraniuk, IEEE TSP 52, 418 (2004),
    "ForWaRD: Fourier-Wavelet Regularized Deconvolution for Ill-Conditioned
    Systems."  Adapted to PSF matching by recovering the kernel ``K`` from the
    observation ``psf_lo = psf_hi * K`` (no measurement noise; the regularizer
    represents model mismatch).

    Steps
    -----
    1. Tikhonov-regularized Fourier inverse of ``psf_hi`` applied to ``psf_lo``
       gives an initial kernel estimate ``K1``.
    2. Redundant (stationary) wavelet decomposition of ``K1``.
    3. Per-subband noise variance estimated from the wavelet decomposition of
       the Tikhonov inverse impulse response (paper eq. for noise propagation).
    4. Hard thresholding of detail coefficients with threshold
       ``threshold_factor * sigma_subband`` gives a "reference" estimate
       ``K_ref``.
    5. Optional wavelet-domain Wiener step that filters ``K1`` using
       ``K_ref^2 / (K_ref^2 + sigma_subband^2)`` as the empirical Wiener gain.
    """
    import pywt

    factor = 1 << int(levels)
    src_padded, pads = _pad_to_multiple(source_psf, factor)
    tgt_padded, _ = _pad_to_multiple(target_psf, factor)

    src_otf = np.fft.fftshift(np.fft.fft2(src_padded))
    tgt_otf = np.fft.fftshift(np.fft.fft2(tgt_padded))
    h2 = np.abs(src_otf) ** 2
    lam = float(reg) * float(np.max(h2))
    inv_filter = np.conj(src_otf) / (h2 + lam)

    K1_otf = inv_filter * tgt_otf
    K1 = np.real(np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(K1_otf))))
    inv_imp = np.real(
        np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(inv_filter)))
    )

    if noise_sigma is None:
        coeffs0 = pywt.wavedec2(K1, wavelet, level=1)
        _, (_, _, cD) = coeffs0[0], coeffs0[1]
        noise_sigma = float(np.median(np.abs(cD)) / 0.6745)
        if noise_sigma <= 0:
            noise_sigma = float(np.std(K1)) * 1e-3

    coeffs_K = pywt.swt2(K1, wavelet, level=levels, trim_approx=False, norm=False)
    coeffs_inv = pywt.swt2(inv_imp, wavelet, level=levels, trim_approx=False, norm=False)

    sigma_sub: list[tuple[float, float, float]] = []
    thresh_levels: list[tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
    for (aK, (h_K, v_K, d_K)), (_, (h_i, v_i, d_i)) in zip(coeffs_K, coeffs_inv):
        s_h = noise_sigma * float(np.sqrt(np.mean(h_i ** 2)))
        s_v = noise_sigma * float(np.sqrt(np.mean(v_i ** 2)))
        s_d = noise_sigma * float(np.sqrt(np.mean(d_i ** 2)))
        sigma_sub.append((s_h, s_v, s_d))
        thr_h = threshold_factor * s_h
        thr_v = threshold_factor * s_v
        thr_d = threshold_factor * s_d
        thresh_levels.append(
            (
                aK,
                (
                    pywt.threshold(h_K, thr_h, mode="hard"),
                    pywt.threshold(v_K, thr_v, mode="hard"),
                    pywt.threshold(d_K, thr_d, mode="hard"),
                ),
            )
        )
    K_ref = pywt.iswt2(thresh_levels, wavelet, norm=False)

    if not apply_wavelet_wiener:
        return _unpad(K_ref, pads)

    coeffs_ref = pywt.swt2(K_ref, wavelet, level=levels, trim_approx=False, norm=False)
    wiener_levels: list[tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
    for (aK, (h_K, v_K, d_K)), (_, (h_R, v_R, d_R)), (s_h, s_v, s_d) in zip(
        coeffs_K, coeffs_ref, sigma_sub
    ):
        def _gain(detail_K: np.ndarray, detail_ref: np.ndarray, sigma: float) -> np.ndarray:
            sig2 = detail_ref ** 2
            n_var = sigma ** 2
            denom = sig2 + n_var
            gain = np.where(denom > 0, sig2 / denom, 0.0)
            return detail_K * gain

        wiener_levels.append(
            (
                aK,
                (
                    _gain(h_K, h_R, s_h),
                    _gain(v_K, v_R, s_v),
                    _gain(d_K, d_R, s_d),
                ),
            )
        )
    K_final = pywt.iswt2(wiener_levels, wavelet, norm=False)
    return _unpad(K_final, pads)


# wrapper around astropy matching kernel that handles padding and recentering
def matching_kernel(
    psf_hi_in: np.ndarray,
    psf_lo_in: np.ndarray,
    *,
    window: object | None = None,
    recenter: bool = False,
    pixel_ratio: float = 1.0,
    method: str = "window",
    reg: float = 1e-3,
    wavelet: str = "db4",
    levels: int = 3,
    threshold_factor: float = 3.0,
    noise_sigma: float | None = None,
    forward_wavelet_wiener: bool = True,
    signal_psd: np.ndarray | None = None,
) -> np.ndarray:
    """Compute a convolution kernel matching ``psf_hi`` to ``psf_lo``.

    The kernel ``k`` is defined such that ``psf_hi * k \approx psf_lo`` when
    convolved.  The Fourier-ratio implementation intentionally does not
    normalize the input PSFs or output kernel; if ``sum(psf_lo) / sum(psf_hi)``
    is not one, that normalization propagates into ``sum(k)``.  If the two
    PSFs have different shapes they are zero padded to a common grid before
    computing the kernel.

    Note
    ----
    This is a low-level routine. Pipeline-facing fitting code should normally
    pass unit-sum PSF shapes and keep finite-stamp PSF sums as throughput
    metadata for final flux corrections. Passing native-sum PSFs here is still
    supported for explicit diagnostics or tests that need a throughput-carrying
    kernel.

    Parameters
    ----------
    psf_hi, psf_lo:
        High- and low-resolution PSF arrays. They may have different shapes.
    window : optional
        Fourier-domain window function used when ``method="window"``.
        Defaults to ``SplitCosineBellWindow(alpha=0.4, beta=0.1)``.
    recenter : bool, optional
        If ``True`` the resulting kernel is shifted to its centroid: a
        center-of-mass first guess refined by a quadratic centroid, applied
        with cubic interpolation and zero padding so the shift conserves
        flux. Defaults to ``False``.
    pixel_ratio : float, optional
        Pixel-scale ratio between the two PSFs. A ratio above one upsamples
        ``psf_lo`` onto the finer grid (how the pipeline passes it, as the
        low-to-high pixel-scale ratio); a ratio below one downsamples
        ``psf_hi`` instead. The resize is flux-conserving cubic interpolation
        (:func:`resize_flux_conserving_inter_cubic`) using the same
        pixel-extent convention as the pipeline's nested block grids, so
        integer scale ratios stay registered. Defaults to ``1.0`` (no
        resampling).
    method : str, optional
        ``"window"`` (default), ``"tikhonov"``, ``"wiener"``, or ``"forward"``
        (ForWaRD Fourier+wavelet regularized deconvolution).
    reg : float, optional
        Regularization parameter for the non-window methods, scaled
        internally by the peak of the inversion denominator
        (``max(|H_hi|^2)``; ``max(|H_hi|^2 P_xx)`` for Wiener) so it is
        dimensionless.

    Returns
    -------
    kernel: ``np.ndarray``
        Convolution kernel with shape equal to the larger of the two input PSFs.
    """
    # pixel_ratio > 0.  For non-unity ratios use OpenCV cubic resize, scaled by
    # factor**2 to conserve integrated flux and preserve the nested block-grid
    # centroid convention.
    if pixel_ratio == 1.0:
        psf_hi = psf_hi_in.copy()
        psf_lo = psf_lo_in.copy()
    else:
        if pixel_ratio > 1.0:
            psf_hi = psf_hi_in.copy()
            psf_lo = resize_flux_conserving_inter_cubic(psf_lo_in, pixel_ratio)
        else:
            psf_lo = psf_lo_in.copy()
            psf_hi = resize_flux_conserving_inter_cubic(psf_hi_in, pixel_ratio)

    if psf_hi.shape != psf_lo.shape:
        ny = max(psf_hi.shape[0], psf_lo.shape[0])
        nx = max(psf_hi.shape[1], psf_lo.shape[1])
        shape = (ny, nx)
        psf_hi = pad_to_shape(psf_hi, shape)
        psf_lo = pad_to_shape(psf_lo, shape)

    if not np.isfinite(psf_hi).all():
        logger.warning("psf 1 contains non-finite values, setting elements to zero ")
        psf_hi[~np.isfinite(psf_hi)] = 0.0

    if not np.isfinite(psf_lo).all():
        logger.warning("psf 2 contains non-finite values, setting elements to zero ")
        psf_lo[~np.isfinite(psf_lo)] = 0.0

    method_key = method.strip().lower()
    if method_key in ("window", "scb", "split_cosine_bell", "tukey"):
        if window is None:
            window = matching.SplitCosineBellWindow(alpha=0.4, beta=0.1)
        kernel = _create_matching_kernel_no_normalize(psf_hi, psf_lo, window=window)
    elif method_key in ("tikhonov", "ridge"):
        kernel = _matching_kernel_tikhonov(psf_hi, psf_lo, reg=reg)
    elif method_key == "wiener":
        kernel = _matching_kernel_wiener(psf_hi, psf_lo, reg=reg, signal_psd=signal_psd)
    elif method_key in ("forward", "forwardrd", "fourier_wavelet"):
        kernel = _matching_kernel_forward(
            psf_hi,
            psf_lo,
            reg=reg,
            wavelet=wavelet,
            levels=levels,
            threshold_factor=threshold_factor,
            noise_sigma=noise_sigma,
            apply_wavelet_wiener=forward_wavelet_wiener,
        )
    else:
        raise ValueError(
            f"Unknown matching kernel method {method!r}. "
            "Expected one of: window, tikhonov, wiener, forward."
        )
    kernel = np.asarray(kernel)

    if not np.isfinite(kernel).all():
        logger.warning("Kernel contains non-finite values, returning zero kernel.")
        return np.zeros_like(kernel)

    if recenter:
        # first guess is center of mass, then fit quadratic centroid
        xcom, ycom = centroid_com(kernel)
        xcen, ycen = centroid_quadratic(kernel, xpeak=xcom, ypeak=ycom, fit_boxsize=7)
        if np.isnan(ycen) or np.isnan(xcen):
            xcen, ycen = xcom, ycom

        if not np.isnan(ycen) and not np.isnan(xcen):
            cx = (kernel.shape[1] - 1) / 2
            cy = (kernel.shape[0] - 1) / 2
            # constant-pad so the shift is flux-conserving (mode="nearest"
            # would replicate edge values and inject bias into kernel.sum).
            kernel = shift(kernel, (cy - ycen, cx - xcen),
                           order=3, mode="constant", cval=0.0)
        else:
            logger.warning("Centroiding failed, kernel not recentered.")

    return kernel


# ------------------------------------------------------------------
# 2. Fourier-space kernel fit
# ------------------------------------------------------------------
def fit_kernel_fourier(img_hi, img_lo, basis, method="lstsq"):
    """
    Solve  FFT(img_hi) * FFT(basis_k) * c_k  =  FFT(img_lo)
    and return a centred real-space kernel.

    Parameters
    ----------
    img_hi : array_like
        High-resolution input image
    img_lo : array_like
        Low-resolution target image
    basis : array_like
        Basis functions (size, size, n_basis)
    method : {"lstsq", "nnls"}, optional
        Fitting method. "lstsq" uses standard least squares,
        "nnls" uses non-negative least squares. Default is "lstsq".
    """
    from scipy.optimize import nnls

    n_pix = img_hi.size  # = size²

    # 1.  Shift arrays so that the PSF/basis centre is at pixel (0,0) **before** FFT
    f_hi = np.fft.fft2(np.fft.ifftshift(img_hi))
    f_lo = np.fft.fft2(np.fft.ifftshift(img_lo))
    f_basis = np.fft.fft2(np.fft.ifftshift(basis, axes=(0, 1)), axes=(0, 1))

    # 2.  Build the least-squares matrix in Fourier space
    nb = basis.shape[-1]
    A = (f_basis * f_hi[..., None] / n_pix).reshape(-1, nb)  # IDL normalisation
    b = (f_lo / n_pix).ravel()

    if method == "lstsq":
        A_ri = np.vstack([A.real, A.imag])
        b_ri = np.concatenate([b.real, b.imag])
        coeffs, *_ = np.linalg.lstsq(A_ri, b_ri, rcond=None)
    elif method == "nnls":
        A_ri = np.vstack([A.real, A.imag])
        b_ri = np.concatenate([b.real, b.imag])
        coeffs, _ = nnls(A_ri, b_ri)
    else:
        raise ValueError(f"method must be 'lstsq' or 'nnls', got '{method}'")

    # 3.  Back to real space – already centred, so **no fftshift here**.
    # Do not normalize the solved kernel: its DC term carries the native
    # target/source flux ratio.
    kernel = np.tensordot(basis, coeffs, axes=([-1], [0]))

    return kernel, coeffs


# ---------------------------------------------------------------------
# Basic WCS utilities
# ---------------------------------------------------------------------
def get_wcs_pscale(wcs, set_attribute=True):
    """Pixel scale in arcsec from a ``WCS`` object."""
    from numpy.linalg import det

    if isinstance(wcs, fits.Header):
        wcs = WCS(wcs, relax=True)

    # assumes wcs in degrees
    pscale = wcs.proj_plane_pixel_scales()[0].value * 3600

    if set_attribute:
        wcs.pscale = pscale
    return pscale


def to_header(wcs, add_naxis=True, relax=True, key=None):
    """Convert WCS to a FITS header with a few extra keywords."""
    hdr = wcs.to_header(relax=relax, key=key)
    if add_naxis:
        if hasattr(wcs, "pixel_shape") and wcs.pixel_shape is not None:
            hdr["NAXIS"] = wcs.naxis
            hdr["NAXIS1"] = wcs.pixel_shape[0]
            hdr["NAXIS2"] = wcs.pixel_shape[1]
        elif hasattr(wcs, "_naxis1"):
            hdr["NAXIS"] = wcs.naxis
            hdr["NAXIS1"] = wcs._naxis1
            hdr["NAXIS2"] = wcs._naxis2

    if hasattr(wcs.wcs, "cd"):
        for i in [0, 1]:
            for j in [0, 1]:
                hdr[f"CD{i + 1}_{j + 1}"] = wcs.wcs.cd[i][j]

    if hasattr(wcs, "sip") and wcs.sip is not None:
        hdr["SIPCRPX1"], hdr["SIPCRPX2"] = wcs.sip.crpix
    return hdr


def get_slice_wcs(wcs, slx, sly):
    """Slice a WCS while propagating SIP and distortion keywords."""
    nx = slx.stop - slx.start
    ny = sly.stop - sly.start
    swcs = wcs.slice((sly, slx))

    if hasattr(swcs, "_naxis1"):
        swcs.naxis1 = swcs._naxis1 = nx
        swcs.naxis2 = swcs._naxis2 = ny
    else:
        swcs._naxis = [nx, ny]
        swcs._naxis1 = nx
        swcs._naxis2 = ny

    if hasattr(swcs, "sip") and swcs.sip is not None:
        for c in [0, 1]:
            swcs.sip.crpix[c] = swcs.wcs.crpix[c]

    acs = [4096 / 2, 2048 / 2]
    dx = swcs.wcs.crpix[0] - acs[0]
    dy = swcs.wcs.crpix[1] - acs[1]
    for ext in ["cpdis1", "cpdis2", "det2im1", "det2im2"]:
        if hasattr(swcs, ext):
            extw = getattr(swcs, ext)
            if extw is not None:
                extw.crval[0] += dx
                extw.crval[1] += dy
                setattr(swcs, ext, extw)
    return swcs
