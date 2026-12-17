"""Compare every quantile with the pinned upstream FP32 CPU forecaster.

Requires numpy, torch, and timestral at revision
 a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff.
Absolute/relative tolerances are both 2e-4 in centered, per-row scale units.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
import json
from pathlib import Path
import struct
import tempfile
import time

import numpy as np
import torch
from timestral import TimestralForecaster

from binding import Native


def reference(model, values, horizon, mask, options):
    forecaster = TimestralForecaster(model.model,
        max_context=options.get("max_context", 32768),
        per_shot_horizon_patches=options.get("block_patches", 32),
        quantile_real_cap_k=options.get("quantile_cap", 1e4),
        extreme_value_threshold=options.get("extreme_value_threshold", 1e30))

    return forecaster.forecast(values, horizon, observation_mask=mask,
        symmetric_averaging=bool(options.get("symmetric_averaging", True)),
        clip_nonnegative=bool(options.get("clip_nonnegative", True))).quantiles.numpy()


def compare(got, expected, values, mask):
    x = np.asarray(values, dtype=np.float32)

    if x.ndim == 1:
        x = x[None, None]
    elif x.ndim == 2:
        x = x[:, None]

    valid = np.isfinite(x)
    if mask is not None:
        valid &= np.asarray(mask).reshape(x.shape).astype(bool)

    clean = np.where(valid, x, 0).astype(np.float64)
    n = np.maximum(valid.sum(-1), 1)
    center = clean.sum(-1) / n
    scale = np.sqrt(np.where(valid, (clean-center[..., None])**2, 0).sum(-1) / n)
    scale = np.maximum(scale, 1.0)

    a = (got.astype(np.float64)-center[..., None, None]) / scale[..., None, None]
    b = (expected.astype(np.float64)-center[..., None, None]) / scale[..., None, None]

    np.testing.assert_allclose(a, b, atol=2e-4, rtol=2e-4)

    assert np.isfinite(got).all()
    assert (np.diff(got, axis=-1) >= 0).all()

    return float(np.max(np.abs(got.astype(np.float64)-expected))), float(np.max(np.abs(a-b)))


def loader_checks(native, model_dir):
    config = json.loads((model_dir / "config.json").read_text())

    with tempfile.TemporaryDirectory(prefix="timestral-loader-") as tmp:
        tmp = Path(tmp)
        (tmp / "model.safetensors").symlink_to((model_dir / "model.safetensors").resolve())

        def rejected():
            error = C.create_string_buffer(512)
            handle = native.lib.timestral_load(str(tmp).encode(), error, len(error))
            if handle:
                native.lib.timestral_free(handle)
                raise AssertionError("invalid checkpoint was accepted")
            assert error.value

        for key, bad in [("patch_size", 16), ("attn_bias", True), ("use_asinh", False),
                         ("norm_eps", 1e-5), ("time_attn_gate", "none"), ("unknown_field", 1)]:
            modified = dict(config)
            modified[key] = bad
            (tmp / "config.json").write_text(json.dumps(modified))
            rejected()

        (tmp / "config.json").write_text(json.dumps(config))
        (tmp / "model.safetensors").unlink()

        bad_headers = [
            '{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,400]}}',
            '{"x":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}}',
            '{"x":{"dtype":"BF16","shape":[1],"data_offsets":[0,4]}}',
            '{"x":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}',
            '{"x":{"dtype":"F32","shape":[9223372036854775807,8],"data_offsets":[0,4]}}',
            '{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},'
            '"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}',
            '{"x":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},'
            '"y":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}',
            '{"x":', '{}',
        ]

        for header in bad_headers:
            h = header.encode()
            h += b' ' * (-len(h) % 8)
            (tmp / "model.safetensors").write_bytes(struct.pack('<Q', len(h)) + h + bytes(4))
            rejected()

        (tmp / "model.safetensors").write_bytes(struct.pack('<Q', 2**64-1))
        rejected()

    print("ok: invalid configs and malformed checkpoint rejection", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--report", type=Path)

    args = parser.parse_args()
    torch.set_num_threads(1)

    model = TimestralForecaster.from_pretrained(args.model, device="cpu")
    native = Native(args.library, args.model)

    rng = np.random.default_rng(1234)
    t = np.arange(256)
    seasonal = (10 + .02*t + np.sin(2*np.pi*t/24)).astype(np.float32)

    mixed = rng.normal(size=(2, 3, 79)).astype(np.float32)
    mixed[0, 0, :37] = np.nan
    mixed[0, 1, 22:65] = np.nan
    mixed[1, 2, :] = np.nan
    mask = rng.random(mixed.shape) > .15

    cases = [
        ("one observation", np.array([4], np.float32), 1, None, {}),
        ("short, unaligned", np.array([1,2,np.nan,3,-1,4,6], np.float32), 17, None, {}),
        ("seasonal default", seasonal, 24, None, {}),
        ("advancing refine", seasonal, 97, None, {}),
        ("no augmentation", -seasonal, 65, None, {"symmetric_averaging":0,"clip_nonnegative":0}),
        ("zero constant", np.zeros(33, np.float32), 33, None, {}),
        ("positive constant", np.full(67, 5, np.float32), 64, None, {}),
        ("negative constant", np.full(67, -5, np.float32), 64, None, {}),
        ("all missing", np.full(65, np.nan, np.float32), 47, None, {}),
        ("batch/variate/masks", mixed, 79, mask, {}),
        ("uncapped quantiles", mixed, 65, mask, {"quantile_cap":0,"symmetric_averaging":0}),
        ("tight cap", seasonal, 97, None, {"quantile_cap":.01}),
        ("small-block rollout", mixed[:1], 161, mask[:1], {"block_patches":2}),
        ("truncated/unaligned context", seasonal, 97, None, {"max_context":65,"block_patches":1}),
        ("single-step context cap", seasonal, 65, None, {"max_context":1,"block_patches":1}),
        ("large level", (1e6+100*seasonal).astype(np.float32), 65, None, {}),
        ("tiny scale", (seasonal*1e-8).astype(np.float32), 65, None, {}),
        ("infinities are missing", np.array([np.inf,1,2,-np.inf,4,np.nan],np.float32), 33, None, {}),
    ]

    if not args.quick:
        long_t = np.arange(33001)
        long = (np.sin(long_t/23) + .0001*long_t).astype(np.float32)

        cases += [
            ("1024 boundary", seasonal, 1024, None, {}),
            ("long-horizon rollout", seasonal, 1057, None, {}),
            ("full context and truncation", long, 33, None, {}),
        ]

    results = []

    try:
        for name, values, horizon, observed, options in cases:
            started = time.perf_counter()
            got = native.forecast(values,horizon,observed,**options)
            seconds = time.perf_counter()-started

            expected = reference(model,values,horizon,observed,options)
            absolute, normalized = compare(got,expected,values,observed)

            print(f"ok: {name:29s} max_abs={absolute:.6g} scale_error={normalized:.6g} C={seconds*1000:.2f}ms",flush=True)
            results.append(dict(case=name,max_absolute_error=absolute,max_scale_error=normalized,native_seconds=seconds))

        with ThreadPoolExecutor(max_workers=3) as pool:
            outputs = list(pool.map(lambda _:native.forecast(mixed,33,mask),range(3)))

        for out in outputs[1:]:
            np.testing.assert_array_equal(out,outputs[0])

        joined = native.forecast(mixed,33,mask)
        for b in range(2):
            single = native.forecast(mixed[b:b+1],33,mask[b:b+1])
            np.testing.assert_allclose(joined[b:b+1],single,atol=2e-4,rtol=2e-4)

        print("ok: concurrent model reuse and batch isolation",flush=True)

        loader_checks(native,args.model)

        if args.report:
            args.report.parent.mkdir(parents=True,exist_ok=True)
            args.report.write_text(json.dumps(dict(library=str(args.library),cases=results),indent=2)+"\n")
    finally:
        native.close()


if __name__ == "__main__":
    main()
