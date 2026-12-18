# SPDX-FileCopyrightText: Copyright (c) 2026 Meta Platforms, Inc.
# SPDX-License-Identifier: MIT
#
# Unit tests for pycvvdp/chroma_upsampling.py
#
# Run with:  python -m tests.test_chroma_upsampling   (or pytest)

import torch

from pycvvdp.chroma_upsampling import (
    CHROMA_420_SAMPLE_LOC_TYPES, resolve_chroma_420_sample_loc_type,
    upsample_chroma)


def _sited_ramp(h, w, h_offset, v_offset, ax, ay):
    # Chroma plane sampling f(x,y) = ax*x + ay*y at the sited chroma
    # positions (2*j + offset), in luma pixel units.
    xs = torch.arange(w, dtype=torch.float64)*2 + h_offset
    ys = torch.arange(h, dtype=torch.float64)*2 + v_offset
    return (ay*ys.view(-1, 1) + ax*xs.view(1, -1)).float()


def test_bilinear_center_matches_interpolate():
    # 4:2:0 bilinear + type 1 (centred) must reproduce the previous
    # behaviour (torch interpolate, align_corners=False).
    torch.manual_seed(0)
    uv = torch.rand(1, 2, 9, 13) - 0.5
    ref = torch.nn.functional.interpolate(uv, scale_factor=2, mode='bilinear')
    out = upsample_chroma(uv, '420', loc_type=1)
    assert out.shape == ref.shape
    assert torch.allclose(out, ref, atol=1e-6), (out-ref).abs().max()


def test_422_ignores_420_loc_type():
    # There is no 4:2:2 sample location type: 4:2:2 chroma is always
    # co-sited with the even luma columns, whatever the 4:2:0 type says.
    torch.manual_seed(2)
    uv = torch.rand(1, 2, 9, 13) - 0.5
    ref = upsample_chroma(uv, '422', loc_type=0)
    assert torch.allclose(ref[..., :, 0::2], uv, atol=1e-6)
    for loc_type in CHROMA_420_SAMPLE_LOC_TYPES:
        out = upsample_chroma(uv, '422', loc_type=loc_type)
        assert torch.equal(out, ref), loc_type


def test_cosited_samples_pass_through():
    # With co-sited chroma, the luma positions that coincide with a chroma
    # sample must return that sample unchanged.
    torch.manual_seed(1)
    uv = torch.rand(1, 2, 8, 10) - 0.5
    out = upsample_chroma(uv, '420', loc_type=2)
    assert torch.allclose(out[..., 0::2, 0::2], uv, atol=1e-6)
    out = upsample_chroma(uv, '422')
    assert torch.allclose(out[..., :, 0::2], uv, atol=1e-6)


def test_constant_is_preserved():
    uv = torch.full((1, 2, 6, 7), 0.25)
    for loc_type in CHROMA_420_SAMPLE_LOC_TYPES:
        out = upsample_chroma(uv, '420', loc_type=loc_type)
        assert out.shape == (1, 2, 12, 14)
        assert torch.allclose(out, uv.new_full(out.shape, 0.25), atol=1e-6), loc_type


def test_loc_type_aligns_ramp():
    # A linear ramp sampled at the chroma positions of each type must be
    # reconstructed at the luma positions (away from the borders), which
    # checks that the filter phases match the location type. Bilinear
    # interpolation reproduces linear functions exactly at any phase.
    h, w = 12, 16
    H, W = 2*h, 2*w
    ax, ay = 0.01, -0.007
    X = torch.arange(W, dtype=torch.float64).view(1, -1)
    Y = torch.arange(H, dtype=torch.float64).view(-1, 1)
    expected = (ax*X + ay*Y).float()
    m = 6  # border margin in luma pixels
    for loc_type, (h_off, v_off) in CHROMA_420_SAMPLE_LOC_TYPES.items():
        uv = _sited_ramp(h, w, h_off, v_off, ax, ay).view(1, 1, h, w)
        out = upsample_chroma(uv, '420', loc_type=loc_type)[0, 0]
        err = (out - expected)[m:-m, m:-m].abs().max()
        assert err < 1e-5, (loc_type, err.item())
    # A wrong type must be detected: type 1 on type-0 data is off by
    # half a luma pixel horizontally: each sample is treated as if it sat
    # 0.5 px further right, so the reconstruction is f(x - 0.5).
    uv = _sited_ramp(h, w, 0.0, 0.5, ax, ay).view(1, 1, h, w)
    out = upsample_chroma(uv, '420', loc_type=1)[0, 0]
    err = (out - expected)[m:-m, m:-m]
    assert torch.allclose(err, torch.full_like(err, -ax*0.5), atol=1e-5)


def test_odd_size_crop():
    uv = torch.rand(1, 2, 5, 7)
    out = upsample_chroma(uv, '420', out_shape=(9, 13))
    assert out.shape == (1, 2, 9, 13)


def test_resolve_loc_type():
    r = resolve_chroma_420_sample_loc_type
    assert r('auto', 'center') == 1
    assert r('auto', 'topleft') == 2
    assert r('auto', 'unspecified') == 0
    assert r('auto', None) == 0
    assert r(None) == 0
    assert r('2', 'center') == 2
    assert r(5) == 5
    for bad in ['6', -1, 'left', 'middle']:
        try:
            r(bad)
            assert False, f'expected ValueError for {bad!r}'
        except ValueError:
            pass


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t()
        print(f'PASS {t.__name__}')
    print(f'{len(tests)} tests passed')
