"""Week 2 — lowering convolution to a matrix multiply (dimensions only)."""


def conv_output_size(size, kernel, stride, padding):
    """Output extent along one spatial axis: floor((size + 2p - k) / s) + 1."""
    return (size + 2 * padding - kernel) // stride + 1


def im2col(input_shape, kernel_shape, stride=1, padding=0):
    """Return the (M, K, N) GEMM dimensions this conv layer lowers to.

    M = H_out * W_out, K = KH * KW * C_in, N = C_out.
    """
    h, w, c_in = input_shape
    kh, kw, k_c_in, c_out = kernel_shape
    if k_c_in != c_in:
        raise ValueError(f"kernel C_in {k_c_in} != input C_in {c_in}")
    if stride < 1 or padding < 0:
        raise ValueError("stride must be >= 1 and padding >= 0")
    if kh > h + 2 * padding or kw > w + 2 * padding:
        raise ValueError("kernel does not fit in the padded input")

    h_out = conv_output_size(h, kh, stride, padding)
    w_out = conv_output_size(w, kw, stride, padding)
    return h_out * w_out, kh * kw * c_in, c_out


def im2col_expansion(input_shape, kernel_shape, stride=1, padding=0):
    """Average duplication of each input element: (M * K) / (H * W * C_in)."""
    m, k, _ = im2col(input_shape, kernel_shape, stride, padding)
    h, w, c_in = input_shape
    return (m * k) / (h * w * c_in)
