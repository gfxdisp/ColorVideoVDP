# SPDX-FileCopyrightText: Copyright (c) 2026 Meta Platforms, Inc.
# SPDX-License-Identifier: MIT
"""
Chroma upsampling (4:2:0 and 4:2:2 to 4:4:4) that is aware of the chroma
sample location.

Each axis is upsampled by 2 with a separable polyphase filter. The filter
phases depend on where the chroma samples sit relative to the luma samples,
so the upsampled chroma lines up with luma. torch.nn.functional.interpolate()
assumes that chroma samples sit at the centre of each 2x2 luma block
(chroma_420_sample_loc_type=1), while H.264, HEVC and MPEG-2 4:2:0 content
is co-sited with the even luma columns (chroma_420_sample_loc_type=0). Using
interpolate() on such content shifts the chroma by half a luma pixel
horizontally.

The 4:2:0 location is described by chroma_420_sample_loc_type (H.273 /
ISO/IEC 23091-2 Subclause 8.7, Chroma420SampleLocType). There is no 4:2:2
equivalent: 4:2:2 chroma (BT.601, BT.709, BT.2020) is always co-sited with
the even luma columns, so the 4:2:0 type is ignored for 4:2:2.
"""

import math

import torch

# chroma_420_sample_loc_type (H.273 / ISO/IEC 23091-2 Subclause 8.7) ->
# (HorizontalOffsetC, VerticalOffsetC): the offset of the first chroma sample
# from the first luma sample, in luma pixels.
CHROMA_420_SAMPLE_LOC_TYPES = {
    0: (0.0, 0.5),  # MPEG-2, H.264, HEVC default
    1: (0.5, 0.5),  # JPEG, MPEG-1 (centred)
    2: (0.0, 0.0),  # Co-sited in both directions (e.g. BT.2020 UHD)
    3: (0.5, 0.0),
    4: (0.0, 1.0),
    5: (0.5, 1.0),
}

# ffprobe 'chroma_location' (AVChromaLocation names) -> chroma_420_sample_loc_type.
# AVChromaLocation is chroma_420_sample_loc_type + 1.
FFMPEG_CHROMA_LOCATIONS = {
    'left': 0, 'center': 1, 'topleft': 2, 'top': 3, 'bottomleft': 4, 'bottom': 5,
}

# The type assumed when a stream does not signal it. The H.264 and HEVC
# specifications infer chroma_sample_loc_type=0 when it is not present.
DEFAULT_CHROMA_420_SAMPLE_LOC_TYPE = 0

# 4:2:2 chroma is horizontally co-sited with the even luma columns.
CHROMA_422_HORIZONTAL_OFFSET = 0.0

CHROMA_UPSAMPLING_METHODS = ['bilinear', 'bicubic', 'lanczos3']
DEFAULT_CHROMA_UPSAMPLING = 'lanczos3'


def resolve_chroma_420_sample_loc_type(loc_type, stream_location=None):
    """
    Return the chroma_420_sample_loc_type (int, 0-5) to use.

    loc_type - user choice: 'auto' (or None), or a type 0-5 (int or str).
    stream_location - the location reported by the container or bitstream
        as an ffprobe 'chroma_location' name (e.g. 'left'), or None if
        unknown.
    """
    if loc_type is None or loc_type == 'auto':
        return FFMPEG_CHROMA_LOCATIONS.get(stream_location, DEFAULT_CHROMA_420_SAMPLE_LOC_TYPE)
    try:
        t = int(loc_type)
    except (TypeError, ValueError):
        t = None
    if t not in CHROMA_420_SAMPLE_LOC_TYPES:
        raise ValueError(f'Unknown chroma_420_sample_loc_type "{loc_type}". '
                         f'Use "auto" or one of: {", ".join(str(k) for k in CHROMA_420_SAMPLE_LOC_TYPES)}')
    return t


def _sinc(x):
    return 1.0 if x == 0 else math.sin(math.pi*x)/(math.pi*x)


def _kernel(method):
    """Return (kernel function, radius) for an interpolation method."""
    if method == 'bilinear':
        return (lambda t: max(0.0, 1.0-abs(t))), 1
    elif method == 'bicubic':
        # Catmull-Rom (Keys, a=-0.5): interpolating and reproduces
        # quadratics exactly.
        a = -0.5
        def cubic(t):
            t = abs(t)
            if t <= 1:
                return (a+2)*t**3 - (a+3)*t**2 + 1
            elif t < 2:
                return a*t**3 - 5*a*t**2 + 8*a*t - 4*a
            return 0.0
        return cubic, 2
    elif method == 'lanczos3':
        return (lambda t: _sinc(t)*_sinc(t/3) if abs(t) < 3 else 0.0), 3
    raise ValueError(f'Unknown chroma upsampling method "{method}". '
                     f'Use one of: {", ".join(CHROMA_UPSAMPLING_METHODS)}')


_filter_cache = {}


def _polyphase_filters(method, offset):
    """
    Build the two filter phases for 2x upsampling along one axis.

    offset - position of the first chroma sample in luma pixels (0, 0.5
        or 1). Chroma sample j sits at luma position 2*j + offset.

    Returns (phases, pad_before, pad_after), where phases[q] is a list of
    (i, weight) pairs with non-zero weights. Output luma sample 2*k + q is
    sum_i weight * chroma[k + i - pad_before].
    """
    key = (method, offset)
    if key in _filter_cache:
        return _filter_cache[key]

    kernel, radius = _kernel(method)
    # Luma position x = 2*k + q is at chroma coordinate k + (q - offset)/2
    phase_pos = [(q - offset)/2 for q in range(2)]
    n_min = math.floor(min(phase_pos)) - radius + 1
    n_max = math.ceil(max(phase_pos)) + radius - 1
    phases = []
    for pos in phase_pos:
        w = [kernel(pos - n) for n in range(n_min, n_max + 1)]
        total = sum(w)
        phases.append([(i, wi/total) for i, wi in enumerate(w) if abs(wi) > 1e-9])

    result = (phases, -n_min, n_max)
    _filter_cache[key] = result
    return result


def _upsample_axis(x, method, offset, dim):
    # x[..., H, W]; dim=-1 upsamples the width, dim=-2 the height
    phases, pad_before, pad_after = _polyphase_filters(method, offset)
    pad = (pad_before, pad_after, 0, 0) if dim == -1 else (0, 0, pad_before, pad_after)
    x_p = torch.nn.functional.pad(x, pad, mode='replicate')
    n = x.shape[dim]
    out = []
    for taps in phases:
        i0, w0 = taps[0]
        y = x_p.narrow(dim, i0, n) * w0
        for i, w in taps[1:]:
            y.add_(x_p.narrow(dim, i, n), alpha=w)
        out.append(y)
    # Interleave the two phases along dim
    y = torch.stack(out, dim=dim)  # [..., n, 2] or [..., n, 2, W]
    shape = list(x.shape)
    shape[dim] = 2*n
    return y.reshape(shape)


def upsample_chroma(uv, chroma_ss, method=DEFAULT_CHROMA_UPSAMPLING, loc_type=DEFAULT_CHROMA_420_SAMPLE_LOC_TYPE, out_shape=None):
    """
    Upsample chroma planes to the luma resolution.

    uv - tensor [B, C, h, w] with the chroma planes (e.g. C=2 for Cb, Cr)
    chroma_ss - '420', '422' or '444'
    method - 'bilinear', 'bicubic' or 'lanczos3'
    loc_type - chroma_420_sample_loc_type, 0-5 (not 'auto'; see
        resolve_chroma_420_sample_loc_type()). Ignored for 4:2:2, which is
        always co-sited with the even luma columns.
    out_shape - optional (H, W) of the luma plane; the result is cropped to
        it (needed for odd luma sizes)

    Returns a tensor [B, C, H, W].
    """
    if chroma_ss == '444':
        return uv

    x = uv
    if chroma_ss == '420':
        h_offset, v_offset = CHROMA_420_SAMPLE_LOC_TYPES[resolve_chroma_420_sample_loc_type(loc_type)]
        x = _upsample_axis(x, method, h_offset, dim=-1)
        x = _upsample_axis(x, method, v_offset, dim=-2)
    elif chroma_ss == '422':
        x = _upsample_axis(x, method, CHROMA_422_HORIZONTAL_OFFSET, dim=-1)
    else:
        raise RuntimeError(f'Unknown chroma subsampling {chroma_ss}')

    if out_shape is not None:
        x = x[..., :out_shape[0], :out_shape[1]]
    return x
