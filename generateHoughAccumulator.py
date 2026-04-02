import numpy as np
from tqdm import tqdm


def generate_hough_accumulator(img, theta_num_bins, rho_num_bins):
    """
    Generate a Hough accumulator array for an edge image.

    Parameters
    ----------
    img : ndarray (H, W)
        Edge image (nonzero pixels are treated as edges).
    theta_num_bins : int
        Number of bins for theta.
    rho_num_bins : int
        Number of bins for rho.

    Returns
    -------
    hough_img : ndarray (rho_num_bins, theta_num_bins)
        Hough accumulator normalized to 0-255.
    """

    # ---------------------------
    # START ADDING YOUR CODE HERE
    # ---------------------------

    # YOU CAN MODIFY/REMOVE THE PART BELOW IF YOU WANT
    # ------------------------------------------------
    # here we assume origin = middle of image, not top-left corner
    # you can fix the top-left corner too (just remove the part below)
    # centre_x = np.floor(W/2);
    # centre_y = np.floor(H/2);
    # x = x - centre_x;
    # y = y - centre_y;
    # ------------------------------------------------

    # Initialize accumulator
    hough_img = np.zeros((rho_num_bins, theta_num_bins), dtype=np.float64)

    # img is an edge image, find edge pixels
    # row_idxs, col_idxs = np.nonzero(img)

    H, W = img.shape

    # Move origin to center
    centre_x = W // 2
    centre_y = H // 2

    thetas = np.linspace(-np.pi/2, np.pi/2, theta_num_bins)

    diag_len = int(np.ceil(np.sqrt(H**2 + W**2)))
    rhos = np.linspace(-diag_len, diag_len, rho_num_bins)

    sin_t = np.sin(thetas)
    cos_t = np.cos(thetas)

    row_idxs, col_idxs = np.nonzero(img)

    for i in tqdm(range(len(row_idxs))):
        y = row_idxs[i] - centre_y
        x = col_idxs[i] - centre_x

        for t_idx in range(theta_num_bins):
            rho = y * cos_t[t_idx] - x * sin_t[t_idx]

            rho_idx = np.argmin(np.abs(rhos - rho))
            hough_img[rho_idx, t_idx] += 1

    if np.max(hough_img) > 0:
        hough_img = hough_img / np.max(hough_img)
        hough_img = hough_img * 255

    # ---------------------------
    # END YOUR CODE HERE
    # ---------------------------

    return hough_img
