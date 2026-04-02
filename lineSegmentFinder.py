import numpy as np
import matplotlib.pyplot as plt
from skimage.color import gray2rgb
from skimage import feature


def line_segment_finder(orig_img, hough_img, hough_threshold):
    """
    Detect line segments from Hough accumulator and draw them on the original image.

    Parameters
    ----------
    orig_img : ndarray (H, W) or (H, W, 3)
        Original grayscale or RGB image.
    hough_img : ndarray (rho_bins, theta_bins)
        Hough accumulator.
    hough_threshold : float
        Threshold above which Hough votes are considered strong.

    Returns
    -------
    cropped_line_img : ndarray
        Annotated image with detected line segments.
    """
    # Ensure image is RGB
    if orig_img.ndim == 2:
        img_rgb = gray2rgb(orig_img)
    else:
        img_rgb = orig_img.copy()

    fig, ax = plt.subplots()
    ax.imshow(img_rgb)
    ax.set_axis_off()

    # --------------------------------------
    # START ADDING YOUR CODE HERE
    # --------------------------------------

    (H, W) = orig_img.shape
    (N_rho, N_theta) = hough_img.shape

    thetas   = np.linspace(-np.pi / 2, np.pi / 2, N_theta)
    diag_len = int(np.ceil(np.sqrt(H ** 2 + W ** 2)))
    rhos     = np.linspace(-diag_len, diag_len, N_rho)

    centre_x = W // 2
    centre_y = H // 2

    dist_tol    = 2
    gap_tol     = 10
    min_seg_len =  50

    gray_img = orig_img if orig_img.ndim == 2 else orig_img.mean(axis=2)
    if gray_img.max() > 1.0:
        gray_img = gray_img / 255.0
    edge_img = feature.canny(gray_img, sigma=2)

    ey, ex   = np.nonzero(edge_img)
    ex_c     = ex - centre_x
    ey_c     = ey - centre_y

    nms_radius  = 20
    suppressed  = np.zeros((N_rho, N_theta), dtype=bool)
    flat_sorted = np.argsort(hough_img.ravel())[::-1]

    for flat_idx in flat_sorted:
        r_idx, t_idx = np.unravel_index(flat_idx, (N_rho, N_theta))

        if hough_img[r_idx, t_idx] < hough_threshold:
            break            
        if suppressed[r_idx, t_idx]:
            continue

        rho   = rhos[r_idx]
        theta = thetas[t_idx]
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)

        perp_dist = np.abs(ey_c * cos_t - ex_c * sin_t - rho)
        mask      = perp_dist <= dist_tol

        if mask.sum() < 2:
            suppressed[max(r_idx - nms_radius, 0):min(r_idx + nms_radius + 1, N_rho),
                       max(t_idx - nms_radius, 0):min(t_idx + nms_radius + 1, N_theta)] = True
            continue

        proj = ex_c[mask] * cos_t + ey_c[mask] * sin_t

        proj_sorted = np.sort(proj)
        gaps        = np.diff(proj_sorted)
        split_pts   = np.where(gaps > gap_tol)[0] + 1
        segments    = np.split(proj_sorted, split_pts)

        for seg in segments:
            if seg[-1] - seg[0] < min_seg_len:
                continue

            s0, s1 = seg[0], seg[-1]

            x0_img = (s0 * cos_t - rho * sin_t) + centre_x
            y0_img = (s0 * sin_t + rho * cos_t) + centre_y
            x1_img = (s1 * cos_t - rho * sin_t) + centre_x
            y1_img = (s1 * sin_t + rho * cos_t) + centre_y

            ax.plot([x0_img, x1_img], [y0_img, y1_img], 'r', linewidth=2)

        suppressed[max(r_idx - nms_radius, 0):min(r_idx + nms_radius + 1, N_rho),
                   max(t_idx - nms_radius, 0):min(t_idx + nms_radius + 1, N_theta)] = True

    ax.set_xlim(0, W - 1)
    ax.set_ylim(0, H - 1)

    # ---------------------------
    # END YOUR CODE HERE
    # ---------------------------

    # Convert figure to image array
    fig.canvas.draw()
    line_detected_img = np.array(fig.canvas.buffer_rgba())[..., 0:3]
    plt.close(fig)

    return line_detected_img
