import numpy as np
import matplotlib.pyplot as plt
from skimage import io
from skimage.color import gray2rgb
from tqdm import tqdm


def line_finder(orig_img, hough_img, hough_threshold):
    """
    Detect lines from Hough accumulator and overlay them on the original image.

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
    line_detected_img : ndarray
        Annotated image with detected lines.
    """

    # Ensure image is RGB for drawing
    if orig_img.ndim == 2:
        img_rgb = gray2rgb(orig_img)
    else:
        img_rgb = orig_img.copy()

    fig, ax = plt.subplots()
    ax.imshow(img_rgb)
    ax.set_axis_off()

    # --------------------------------------
    # TODO: START ADDING YOUR CODE HERE
    # --------------------------------------

    H, W = orig_img.shape[:2]
    N_rho, N_theta = hough_img.shape
    thetas = np.linspace(-np.pi/2, np.pi/2, N_theta)
    diag_len = int(np.ceil(np.sqrt(H**2 + W**2)))
    rhos = np.linspace(-diag_len, diag_len, N_rho)

    centre_x = W // 2
    centre_y = H // 2

    nms_radius = 20
    suppressed = np.zeros((N_rho, N_theta), dtype=bool)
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

        if abs(cos_t) > 1e-6:
            x0_img, x1_img = 0, W - 1
            y0_img = (rho + (x0_img - centre_x) * sin_t) / cos_t + centre_y
            y1_img = (rho + (x1_img - centre_x) * sin_t) / cos_t + centre_y
        else:
            y0_img, y1_img = 0, H - 1
            x0_img = (y0_img - centre_y) * cos_t / sin_t - rho / sin_t + centre_x
            x1_img = (y1_img - centre_y) * cos_t / sin_t - rho / sin_t + centre_x

        ax.plot([x0_img, x1_img], [y0_img, y1_img], 'r', linewidth=1.5)

        r_lo = max(r_idx - nms_radius, 0)
        r_hi = min(r_idx + nms_radius + 1, N_rho)
        t_lo = max(t_idx - nms_radius, 0)
        t_hi = min(t_idx + nms_radius + 1, N_theta)
        suppressed[r_lo:r_hi, t_lo:t_hi] = True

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
