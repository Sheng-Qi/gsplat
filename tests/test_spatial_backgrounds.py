import ast
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Optional
from unittest.mock import patch

import pytest
import torch

from gsplat._background import prepare_backgrounds
from gsplat.cuda import _torch_impl
from gsplat.cuda._backend import _C
from gsplat.cuda._wrapper import isect_offset_encode, isect_tiles, rasterize_to_pixels
from gsplat.rendering import (
    _rasterization,
    rasterization,
    rasterization_2dgs,
    rasterization_2dgs_inria_wrapper,
    rasterization_inria_wrapper,
)


def projected_scene(image_dims=(1,), channels=3, count=2, height=7, width=9):
    means = torch.tensor([[4.2, 3.1], [3.7, 3.8]], device="cuda")[:count]
    conics = torch.tensor([[0.055, 0.004, 0.065], [0.07, -0.003, 0.05]], device="cuda")[
        :count
    ]
    colors = torch.linspace(0.1, 0.9, 2 * channels, device="cuda").reshape(2, channels)[
        :count
    ]
    opacities = torch.tensor([0.31, 0.42], device="cuda")[:count]
    values = [means, conics, colors, opacities]
    values = [value.expand(image_dims + value.shape).clone() for value in values]
    tile_width = math.ceil(width / 16)
    tile_height = math.ceil(height / 16)
    depths = torch.arange(1, count + 1, device="cuda", dtype=torch.float32).expand(
        image_dims + (count,)
    )
    radii = torch.full(image_dims + (count, 2), 100, device="cuda", dtype=torch.int32)
    intersection_means = values[0] if image_dims else values[0].unsqueeze(0)
    intersection_radii = radii if image_dims else radii.unsqueeze(0)
    intersection_depths = depths if image_dims else depths.unsqueeze(0)
    _, intersections, flatten_ids = isect_tiles(
        intersection_means,
        intersection_radii,
        intersection_depths,
        16,
        tile_width,
        tile_height,
    )
    offsets = isect_offset_encode(
        intersections, math.prod(image_dims), tile_width, tile_height
    )
    offsets = offsets.reshape(image_dims + (tile_height, tile_width))
    return values, offsets, flatten_ids


def native_render(
    values, offsets, flatten_ids, background, height=7, width=9, packed=False
):
    return rasterize_to_pixels(
        *values,
        width,
        height,
        16,
        offsets,
        flatten_ids,
        backgrounds=background,
        packed=packed,
    )


def dense_reference(values, background, height=7, width=9):
    means, conics, colors, opacities = values
    image_dims = means.shape[:-2]
    row, column = torch.meshgrid(
        torch.arange(height, device="cuda", dtype=means.dtype) + 0.5,
        torch.arange(width, device="cuda", dtype=means.dtype) + 0.5,
        indexing="ij",
    )
    delta = (
        torch.stack((column, row), dim=-1)[..., None, :] - means[..., None, None, :, :]
    )
    sigma = (
        0.5
        * (
            conics[..., None, None, :, 0] * delta[..., 0].square()
            + conics[..., None, None, :, 2] * delta[..., 1].square()
        )
        + conics[..., None, None, :, 1] * delta[..., 0] * delta[..., 1]
    )
    alpha = (opacities[..., None, None, :] * torch.exp(-sigma)).clamp_max(0.999)
    alpha = torch.where((sigma >= 0) & (alpha >= 1.0 / 255.0), alpha, 0)
    transmission = torch.ones(
        image_dims + (height, width, 1), device="cuda", dtype=means.dtype
    )
    rendered = torch.zeros(
        image_dims + (height, width, colors.shape[-1]), device="cuda", dtype=means.dtype
    )
    for gaussian_index in range(means.shape[-2]):
        weight = transmission * alpha[..., gaussian_index, None]
        rendered = rendered + weight * colors[..., None, None, gaussian_index, :]
        transmission = transmission * (1 - alpha[..., gaussian_index, None])
    if background.ndim == len(image_dims) + 1:
        background = background[..., None, None, :]
    return rendered + transmission * background, 1 - transmission


@pytest.mark.parametrize("image_dims", [(), (1,), (2, 2)])
@pytest.mark.parametrize("channels", [3, 6, 7, 35])
@pytest.mark.parametrize("packed", [False, True])
def test_constant_image_matches_legacy(image_dims, channels, packed):
    values, offsets, flatten_ids = projected_scene(image_dims, channels)
    if packed:
        values = [
            value.reshape((-1,) + value.shape[len(image_dims) + 1 :])
            for value in values
        ]
    color = torch.rand(image_dims + (channels,), device="cuda", requires_grad=True)
    image = (
        color.detach()[..., None, None, :]
        .expand(image_dims + (7, 9, channels))
        .clone()
        .requires_grad_()
    )
    rendered_color, alpha_color = native_render(
        values, offsets, flatten_ids, color, packed=packed
    )
    rendered_image, alpha_image = native_render(
        values, offsets, flatten_ids, image, packed=packed
    )
    torch.testing.assert_close(rendered_color, rendered_image, rtol=0, atol=0)
    torch.testing.assert_close(alpha_color, alpha_image, rtol=0, atol=0)
    rendered_color.sum().backward()
    rendered_image.sum().backward()
    torch.testing.assert_close(color.grad, image.grad.sum(dim=(-3, -2)))


@pytest.mark.parametrize("count", [0, 1])
@pytest.mark.parametrize("packed", [False, True])
def test_empty_sparse_and_uncovered_pixels(count, packed):
    values, offsets, flatten_ids = projected_scene((1,), 6, count, height=19, width=21)
    if packed:
        values = [value.squeeze(0) for value in values]
    background = torch.rand((1, 19, 21, 6), device="cuda", requires_grad=True)
    rendered, alpha = native_render(
        values, offsets, flatten_ids, background, 19, 21, packed
    )
    assert torch.isfinite(rendered).all()
    if count == 0:
        torch.testing.assert_close(rendered, background, rtol=0, atol=0)
        assert torch.count_nonzero(alpha) == 0
    else:
        assert torch.count_nonzero(alpha == 0) > 0
        torch.testing.assert_close(
            rendered[alpha[..., 0] == 0], background[alpha[..., 0] == 0]
        )
    rendered.sum().backward()
    torch.testing.assert_close(background.grad, (1 - alpha).expand_as(background))


def test_reference_and_all_projected_gradients():
    values, offsets, flatten_ids = projected_scene((2, 2), 6)
    values = [value.requires_grad_() for value in values]
    background = torch.rand((2, 2, 7, 9, 6), device="cuda", requires_grad=True)
    reference_values = [value.detach().double().requires_grad_() for value in values]
    reference_background = background.detach().double().requires_grad_()
    rendered, alpha = native_render(values, offsets, flatten_ids, background)
    expected, expected_alpha = dense_reference(reference_values, reference_background)
    torch.testing.assert_close(rendered.double(), expected, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(alpha.double(), expected_alpha, rtol=2e-5, atol=2e-6)
    color_weight = torch.randn_like(rendered)
    alpha_weight = torch.randn_like(alpha)
    (rendered.mul(color_weight).sum() + alpha.mul(alpha_weight).sum()).backward()
    (
        expected.mul(color_weight).sum() + expected_alpha.mul(alpha_weight).sum()
    ).backward()
    for actual_value, reference_value in zip(
        values + [background], reference_values + [reference_background]
    ):
        torch.testing.assert_close(
            actual_value.grad.double(), reference_value.grad, rtol=3e-4, atol=3e-5
        )


@pytest.mark.parametrize("parameter_index", range(5))
def test_finite_difference(parameter_index):
    values, offsets, flatten_ids = projected_scene()
    background = torch.rand((1, 7, 9, 3), device="cuda")
    parameters = [value.requires_grad_() for value in values + [background]]
    color_weight = torch.randn((1, 7, 9, 3), device="cuda")
    alpha_weight = torch.randn((1, 7, 9, 1), device="cuda")

    def objective():
        rendered, alpha = native_render(
            parameters[:4], offsets, flatten_ids, parameters[4]
        )
        return (rendered * color_weight).sum() + (alpha * alpha_weight).sum()

    objective().backward()
    parameter = parameters[parameter_index]
    coordinate = parameter.numel() // 2
    analytic = parameter.grad.flatten()[coordinate].item()
    step = 0.001
    with torch.no_grad():
        original = parameter.flatten()[coordinate].item()
        parameter.flatten()[coordinate] = original + step
        positive = objective().item()
        parameter.flatten()[coordinate] = original - step
        negative = objective().item()
        parameter.flatten()[coordinate] = original
    assert analytic == pytest.approx(
        (positive - negative) / (2 * step), rel=0.02, abs=0.003
    )


@pytest.mark.parametrize("spatial", [False, True])
def test_existing_torch_reference(spatial):
    values, offsets, flatten_ids = projected_scene()
    background_shape = (1, 7, 9, 3) if spatial else (1, 3)
    background = torch.rand(background_shape, device="cuda", requires_grad=True)
    actual_values = [value.requires_grad_() for value in values]
    expected_values = [value.detach().clone().requires_grad_() for value in values]
    expected_background = background.detach().clone().requires_grad_()
    actual, alpha = native_render(actual_values, offsets, flatten_ids, background)
    expected, expected_alpha = _torch_impl._rasterize_to_pixels(
        *expected_values,
        9,
        7,
        16,
        offsets,
        flatten_ids,
        backgrounds=expected_background,
    )
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(alpha, expected_alpha, rtol=2e-5, atol=2e-6)
    (actual.square().sum() + alpha.square().sum()).backward()
    (expected.square().sum() + expected_alpha.square().sum()).backward()
    for actual_value, expected_value in zip(
        actual_values + [background], expected_values + [expected_background]
    ):
        torch.testing.assert_close(
            actual_value.grad, expected_value.grad, rtol=4e-4, atol=4e-5
        )


def world_scene(count=2):
    return dict(
        means=torch.tensor([[0.04, 0.03, 3.0], [-0.1, 0.1, 4.0]], device="cuda")[
            :count
        ],
        quats=torch.tensor(
            [[1.0, 0.04, 0.02, 0.03], [1.0, -0.02, 0.03, 0.01]], device="cuda"
        )[:count],
        scales=torch.tensor([[0.5, 0.4, 0.3], [0.4, 0.5, 0.4]], device="cuda")[:count],
        opacities=torch.tensor([0.31, 0.42], device="cuda")[:count],
        colors=torch.tensor([[0.3, 0.6, 0.8], [0.7, 0.2, 0.4]], device="cuda")[:count],
        motions=torch.zeros((count, 3), device="cuda"),
        viewmats=torch.eye(4, device="cuda")[None],
        Ks=torch.tensor(
            [[[10.0, 0.0, 4.5], [0.0, 10.0, 3.5], [0.0, 0.0, 1.0]]], device="cuda"
        ),
        width=9,
        height=7,
    )


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("mode", ["RGB", "RGB+DF"])
def test_public_forward_backward(packed, mode):
    scene = world_scene()
    if mode == "RGB+DF" and not packed:
        with pytest.raises(
            AssertionError, match="calc_flows2d is not currently supported"
        ):
            rasterization(**scene, render_mode=mode, packed=packed)
        return
    for name in ("means", "quats", "scales", "opacities", "colors"):
        scene[name].requires_grad_()
    background = torch.rand((1, 7, 9, 3), device="cuda", requires_grad=True)
    rendered, alpha, metadata = rasterization(
        **scene, backgrounds=background, render_mode=mode, packed=packed
    )
    assert rendered.shape == (1, 7, 9, 6 if mode == "RGB+DF" else 3)
    rendered.sum().backward()
    for name in ("means", "quats", "scales", "opacities", "colors"):
        assert scene[name].grad is not None
        assert torch.isfinite(scene[name].grad).all()
    torch.testing.assert_close(background.grad, (1 - alpha).expand_as(background))
    if mode == "RGB+DF":
        torch.testing.assert_close(
            rendered[..., 4:], torch.zeros_like(rendered[..., 4:])
        )
        without, _, _ = rasterization(
            **scene, backgrounds=None, render_mode=mode, packed=packed
        )
        torch.testing.assert_close(rendered[..., 3:], without[..., 3:])


def test_public_reference_and_world_gradients():
    scene = world_scene()
    scene.pop("motions")
    differentiable = ("means", "quats", "scales", "opacities", "colors")
    for name in differentiable:
        scene[name].requires_grad_()
    expected_scene = {
        name: (
            value.detach().clone().requires_grad_(value.requires_grad)
            if isinstance(value, torch.Tensor)
            else value
        )
        for name, value in scene.items()
    }
    background = torch.rand((1, 7, 9, 3), device="cuda", requires_grad=True)
    expected_background = background.detach().clone().requires_grad_()
    actual, alpha, _ = rasterization(
        **scene, backgrounds=background, packed=False, render_mode="RGB+D"
    )
    expected, expected_alpha, _ = _rasterization(
        **expected_scene, backgrounds=expected_background, render_mode="RGB+D"
    )
    torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-5)
    torch.testing.assert_close(alpha, expected_alpha, rtol=3e-4, atol=3e-5)
    (actual.square().sum() + alpha.square().sum()).backward()
    (expected.square().sum() + expected_alpha.square().sum()).backward()
    for name in differentiable:
        torch.testing.assert_close(
            scene[name].grad, expected_scene[name].grad, rtol=0.002, atol=0.0003
        )
    torch.testing.assert_close(
        background.grad, expected_background.grad, rtol=3e-4, atol=3e-5
    )


@pytest.mark.parametrize("packed", [False, True])
def test_public_empty_rgbdf(packed):
    scene = world_scene(0)
    background = torch.rand((1, 7, 9, 3), device="cuda", requires_grad=True)
    rendered, alpha, _ = rasterization(
        **scene, backgrounds=background, render_mode="RGB+DF", packed=packed
    )
    torch.testing.assert_close(rendered[..., :3], background, rtol=0, atol=0)
    assert torch.count_nonzero(rendered[..., 3:]) == 0
    assert torch.count_nonzero(alpha) == 0
    rendered.sum().backward()
    torch.testing.assert_close(background.grad, torch.ones_like(background))


def test_public_invisible_gaussians():
    scene = world_scene()
    scene["means"][:, 2] = -3
    background = torch.rand((1, 7, 9, 3), device="cuda", requires_grad=True)
    rendered, alpha, _ = rasterization(
        **scene, backgrounds=background, render_mode="RGB+DF"
    )
    torch.testing.assert_close(rendered[..., :3], background, rtol=0, atol=0)
    assert torch.count_nonzero(rendered[..., 3:]) == 0
    assert torch.count_nonzero(alpha) == 0
    rendered.sum().backward()
    torch.testing.assert_close(background.grad, torch.ones_like(background))


def test_public_constant_rgbdf():
    scene = world_scene()
    background = torch.rand((1, 3), device="cuda", requires_grad=True)
    image = (
        background.detach()[:, None, None, :]
        .expand(1, 7, 9, 3)
        .clone()
        .requires_grad_()
    )
    legacy, legacy_alpha, _ = rasterization(
        **scene, backgrounds=background, render_mode="RGB+DF"
    )
    spatial, spatial_alpha, _ = rasterization(
        **scene, backgrounds=image, render_mode="RGB+DF"
    )
    torch.testing.assert_close(legacy, spatial, rtol=0, atol=0)
    torch.testing.assert_close(legacy_alpha, spatial_alpha, rtol=0, atol=0)
    legacy.sum().backward()
    spatial.sum().backward()
    torch.testing.assert_close(background.grad, image.grad.sum(dim=(1, 2)))


@pytest.mark.parametrize(
    "entrypoint",
    [rasterization_2dgs, rasterization_2dgs_inria_wrapper, rasterization_inria_wrapper],
)
def test_unsupported_public_paths(entrypoint):
    scene = world_scene()
    scene.pop("motions")
    with pytest.raises(NotImplementedError, match="Spatial backgrounds"):
        entrypoint(**scene, backgrounds=torch.zeros((1, 7, 9, 3), device="cuda"))


@pytest.mark.parametrize("packed", [False, True])
def test_public_batched_flattened_and_chunked(packed):
    scene = world_scene()
    for name, value in list(scene.items()):
        if isinstance(value, torch.Tensor):
            scene[name] = value.expand((2, 2) + value.shape).clone()
    background = torch.rand((4, 7, 9, 3), device="cuda", requires_grad=True)
    mode = "RGB+DF" if packed else "RGB+D"
    rendered, alpha, _ = rasterization(
        **scene,
        backgrounds=background,
        render_mode=mode,
        packed=packed,
        channel_chunk=2,
    )
    assert rendered.shape == (2, 2, 1, 7, 9, 6 if packed else 4)
    rendered.sum().backward()
    torch.testing.assert_close(
        background.grad,
        (1 - alpha).expand((2, 2, 1, 7, 9, 3)).reshape(background.shape),
    )


def test_flattened_batch_and_scalar_backgrounds():
    for image_dims in ((), (2, 3)):
        reference = torch.zeros((3,), device="cuda")
        for spatial in (False, True):
            shape = (math.prod(image_dims),) + ((7, 9) if spatial else ()) + (3,)
            background = torch.rand(shape, device="cuda", requires_grad=True)
            result = prepare_backgrounds(background, image_dims, 7, 9, 3, reference)
            assert result.shape == image_dims + ((7, 9) if spatial else ()) + (3,)
            result.sum().backward()
            torch.testing.assert_close(background.grad, torch.ones_like(background))
    values, offsets, flatten_ids = projected_scene((2, 2))
    background = torch.rand((4, 7, 9, 3), device="cuda", requires_grad=True)
    rendered, _ = native_render(values, offsets, flatten_ids, background)
    rendered.sum().backward()
    assert background.grad.shape == background.shape


def test_validation_and_native_guards():
    values, offsets, flatten_ids = projected_scene()
    for background in (
        torch.zeros((2, 3), device="cuda"),
        torch.zeros((1, 8, 9, 3), device="cuda"),
        torch.zeros((1, 3)),
        torch.zeros((1, 3), device="cuda", dtype=torch.float64),
    ):
        with pytest.raises(ValueError, match="backgrounds"):
            native_render(values, offsets, flatten_ids, background)
    with pytest.raises(RuntimeError, match="backgrounds"):
        torch.ops.gsplat.rasterize_to_pixels_3dgs_fwd(
            *values,
            torch.zeros((1, 8, 9, 3), device="cuda"),
            None,
            9,
            7,
            16,
            offsets,
            flatten_ids,
        )
    with pytest.raises(NotImplementedError, match="Spatial backgrounds"):
        rasterization(
            **world_scene(),
            backgrounds=torch.zeros((1, 7, 9, 3), device="cuda"),
            with_eval3d=True,
            packed=False,
        )


def test_renderer_keyword_contract():
    renderer_path = (
        Path(__file__).resolve().parents[3] / "src/gauss4d/renderer/gsplat_renderer.py"
    )
    tree = ast.parse(renderer_path.read_text())
    renderer_class = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "GsplatRenderer"
    )

    class TestBase(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.rand_bg = True
            self.default_bg_color = torch.zeros(3)
            self.near = 0.01
            self.far = 100

    class TestParams:
        pass

    captured = {}

    def fake_rasterization(**kwargs):
        captured.update(kwargs)
        return (
            torch.zeros((1, 7, 9, 6), device="cuda"),
            torch.zeros((1, 7, 9, 1), device="cuda"),
            dict(
                gaussian_ids=torch.tensor([0], device="cuda"),
                means2d=torch.zeros((1, 2), device="cuda"),
            ),
        )

    namespace = dict(
        torch=torch,
        Optional=Optional,
        Dict=Dict,
        BaseRenderer=TestBase,
        SampleMetadata=object,
        BaseGaussParams=TestParams,
        Gauss4DParams=TestParams,
        override=lambda function: function,
        rasterization=fake_rasterization,
    )
    exec(
        compile(
            ast.Module(body=[renderer_class], type_ignores=[]),
            str(renderer_path),
            "exec",
        ),
        namespace,
    )
    params = TestParams()
    scene = world_scene()
    params.xyz = scene["means"]
    params.t = torch.zeros((2, 1), device="cuda")
    params.t_scales = torch.ones((2, 1), device="cuda")
    params.motions = scene["motions"]
    params.opacities = scene["opacities"][:, None]
    params.rotations = scene["quats"]
    params.xyz_scales = scene["scales"]
    params.features = scene["colors"]
    params.sh_degree = None
    metadata = SimpleNamespace(
        timestamp=0,
        world_view_transform=torch.eye(4),
        Ks_torch=scene["Ks"][0],
        camera_info=SimpleNamespace(height=7, width=9),
    )
    renderer = namespace["GsplatRenderer"]()
    for shape in ((3,), (3, 7, 9)):
        background = torch.rand(shape, device="cuda", requires_grad=True)
        with patch(
            "torch.rand",
            side_effect=AssertionError("explicit background must override rand_bg"),
        ):
            renderer(metadata, params, background=background)
        assert renderer.bg_color is background
        actual = captured["backgrounds"]
        assert actual.is_contiguous()
        assert actual.shape == ((1, 3) if len(shape) == 1 else (1, 7, 9, 3))
        actual.sum().backward()
        torch.testing.assert_close(background.grad, torch.ones_like(background))
    renderer.rand_bg = False
    renderer(metadata, params)
    torch.testing.assert_close(renderer.bg_color, renderer.default_bg_color.cuda())
    renderer.rand_bg = True
    renderer(metadata, params)
    assert renderer.bg_color.shape == (3,)


@pytest.mark.parametrize("height,width", [(1080, 1920), (2160, 3840)])
def test_full_resolution_memory(height, width):
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    background = torch.rand((1, height, width, 3), device="cuda", requires_grad=True)
    scene = world_scene(1)
    scene.update(height=height, width=width)
    rendered, alpha, _ = rasterization(
        **scene, backgrounds=background, render_mode="RGB+DF"
    )
    rendered.sum().backward()
    torch.cuda.synchronize()
    assert torch.isfinite(rendered).all()
    torch.testing.assert_close(background.grad, (1 - alpha).expand_as(background))
    metrics = dict(
        height=height,
        width=width,
        channels=6,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        incremental_peak_bytes=torch.cuda.max_memory_allocated() - baseline,
    )
    print("MEMORY_SMOKE", json.dumps(metrics))
    output = os.environ.get("SPATIAL_BACKGROUND_TEST_OUTPUT")
    if output:
        destination = Path(output) / f"memory-{width}x{height}.json"
        with destination.open("x") as stream:
            json.dump(metrics, stream, indent=2)
