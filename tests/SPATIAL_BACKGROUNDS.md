# Spatial backgrounds (standard 3DGS)

`rasterization(..., backgrounds=...)` accepts image colors `[..., C, D]` and
spatial backgrounds `[..., C, H, W, D]`. Flattened batch/camera dimensions
`[I, D]` and `[I, H, W, D]` are normalized before dispatch. Low-level
`rasterize_to_pixels` uses its `isect_offsets` image dimensions, including an
empty tuple for a single scalar image. Background dtype/device must match colors.

Forward rendering adds residual transmittance times the selected pixel. Backward
uses the same pixel in Gaussian derivatives, including opacity. A differentiable
spatial background receives `dL/dRGB * (1 - alpha)` at each pixel; legacy colors
receive its sum over height and width. Feature channel padding preserves all image
dimensions. Depth/flow background channels in RGB+DF are zero.

Spatial backgrounds are not implemented for eval3d, distributed rendering or
2DGS; these optional paths reject them. No mask argument is needed. Legacy
image-color backgrounds remain supported.

Flow projection already requires `packed=True`; this change does not add dense
flow projection. Zero-Gaussian spatial inputs bypass the pre-existing packed
projection zero-size failure and return background/zero auxiliary channels and
alpha. Empty or invisible rasterization inputs are supported by the native path.

The Gauss4D renderer accepts `renderer(meta, params, background=...)`, where the
keyword is an RGB vector or CHW RGB image. Explicit input overrides `rand_bg`;
`renderer.bg_color` retains the chosen vector or CHW image. NHWC conversion is
contiguous and differentiable. `None` retains legacy random/default selection.
The legacy engine's vector-only background composition must not run with images.

Run only `tests/test_spatial_backgrounds.py` using the isolated interpreter and
the operational runner under the validation output root. Tests include native
versus independent dense reference derivatives, nerfacc reference derivatives,
finite differences, packed/dense, empty/sparse, scalar/multi-dimensional batches,
channel padding, RGB+DF zero auxiliary channels, renderer contract and synthetic
1080p/4K forward/backward memory smoke tests. Renderer API testing executes its
actual class AST with mocked model/metadata dependencies, not a model import.