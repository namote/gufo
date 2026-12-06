#!/usr/bin/env python3
"""Measure native errors against CPU F32 block and flow-equation references.

Offline model inference only. No remote inference/API calls. See the model's
UPSTREAM.md for the source and model revisions used for qualification.
"""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import QwenImage21Pipeline
from PIL import Image

from definition import diffusion_block, phases_from_positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--production-report", type=Path,
                        help="comparison.json for the matched production dump, scored in CPU F32")
    parser.add_argument("--prompt", default="A red cube on a white table.")
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--teacher-force", action="store_true",
                        help="Replay each official block with Gufo's saved block inputs")
    parser.add_argument("--skip-decode", action="store_true",
                        help="Compare denoising latents without running the VAE decoder")
    args = parser.parse_args()
    torch.set_num_threads(8)
    args.output.mkdir(parents=True, exist_ok=True)
    pipe = QwenImage21Pipeline.from_pretrained(
        args.model, torch_dtype=torch.float32, local_files_only=True
    ).to("cpu")
    records = {"reference": {"prompt_sha256": hashlib.sha256(args.prompt.encode()).hexdigest(),
                             "image_sha256": hashlib.sha256(args.image.read_bytes()).hexdigest() if args.image else None,
                             "size": args.size, "steps": args.steps,
                             "device": "cpu", "dtype": "F32", "torch": torch.__version__,
                             "transformers": version("transformers"),
                             "diffusers": version("diffusers"),
                             "model_revision": Path(args.model).name,
                             "teacher_forced": args.teacher_force,
                             "decoded": not args.skip_decode}}
    shapes = {}
    shape_file = args.native / "shapes.tsv"
    if shape_file.exists():
        for line in shape_file.read_text().splitlines():
            name, rows, cols = line.split("\t")
            shapes[name] = (int(rows), int(cols))
    step = [0]

    def replace(name, tensor, channel_first=False):
        path = args.native / f"{name}.f32"
        if not args.teacher_force or not path.exists():
            return tensor
        array = np.fromfile(path, dtype=np.float32)
        value = torch.from_numpy(array.copy())
        if channel_first:
            height, width = tensor.shape[-2:]
            value = value.reshape(tensor.shape[0], height, width, tensor.shape[1])
            value = value.permute(0, 3, 1, 2)
            if tensor.ndim == 5:
                value = value.unsqueeze(2)
        else:
            value = value.reshape(tensor.shape)
        return value.to(tensor)

    def input_hook(name, channel_first=False, compare_input=False):
        def hook(module, inputs, kwargs):
            key = name()
            value = inputs[0] if inputs else kwargs["hidden_states"]
            if compare_input:
                compare(key, value, channel_first)
            value = replace(key, value, channel_first)
            if inputs:
                return (value, *inputs[1:]), kwargs
            kwargs = dict(kwargs)
            kwargs["hidden_states"] = value
            return inputs, kwargs
        return hook

    def compare(name, value, channel_first=False, *, native_name=None):
        source = args.native / f"{native_name or name}.f32"
        if not source.exists():
            return
        if isinstance(value, (tuple, list)):
            value = value[0]
        if channel_first:
            if value.ndim == 5:
                value = value[:, :, 0]
            value = value.permute(0, 2, 3, 1)
        actual = value.detach().float().cpu().numpy().reshape(-1)
        native = np.fromfile(source, dtype=np.float32)
        actual.tofile(args.output / f"{name}.f32")
        if name.startswith("definition.") and shapes.get(native_name) != tuple(value.shape):
            records[name] = {"shape_mismatch": [shapes.get(native_name), list(value.shape)]}
        elif actual.size != native.size:
            records[name] = {"shape_mismatch": [native.size, actual.size]}
        else:
            a, b = actual.astype(np.float64), native.astype(np.float64)
            diff = a - b
            records[name] = {
                "elements": a.size,
                "max_abs": float(np.max(np.abs(diff))),
                "relative_l2": float(np.linalg.norm(diff) / max(np.linalg.norm(a), 1e-30)),
                "cosine": float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30)),
                "exact_fraction": float(np.mean(a == b)),
            }
        print(name, json.dumps(records[name]), flush=True)
        (args.output / "comparison.json").write_text(json.dumps(records, indent=2) + "\n")

    lm = pipe.text_encoder.model.language_model
    # The next layer's input includes vision replacement / DeepStack additions;
    # the embed_tokens and decoder-layer output hooks do not.
    for i, layer in enumerate(lm.layers):
        layer.register_forward_pre_hook(input_hook(
            lambda i=i: "text.embedding" if i == 0 else f"text.block.{i - 1}",
            compare_input=True,
        ), with_kwargs=True)
    lm.layers[-1].register_forward_hook(
        lambda module, inputs, out: compare("text.block.35", out))
    visual = pipe.text_encoder.model.visual
    for i, block in enumerate(visual.blocks):
        block.register_forward_pre_hook(input_hook(
            lambda i=i: "vision.embedding" if i == 0 else f"vision.block.{i - 1}",
            compare_input=(i == 0),
        ), with_kwargs=True)
        block.register_forward_hook(lambda module, inputs, out, i=i: compare(f"vision.block.{i}", out))
    visual.merger.register_forward_hook(lambda module, inputs, out: compare("vision.output", out))
    encode_vae_image = pipe._encode_vae_image

    def compare_encoded_image(*inputs, **kwargs):
        value = encode_vae_image(*inputs, **kwargs)
        compare("vae.encoded", value, True)
        return value

    pipe._encode_vae_image = compare_encoded_image
    for i, layer in enumerate(pipe.transformer.transformer_blocks):
        def dit_input(module, inputs, kwargs, i=i):
            kwargs = dict(kwargs)
            name = f"dit.{step[0]}.input" if i == 0 else f"dit.{step[0]}.block.{i - 1}"
            if i == 0:
                compare(name, kwargs["hidden_states"])
                compare(f"dit.{step[0]}.modulation", kwargs["modulation"])
            kwargs["hidden_states"] = replace(name, kwargs["hidden_states"])
            kwargs["modulation"] = replace(f"dit.{step[0]}.modulation", kwargs["modulation"])
            return inputs, kwargs
        layer.register_forward_pre_hook(dit_input, with_kwargs=True)
        layer.register_forward_hook(
            lambda module, inputs, out, i=i: compare(f"dit.{step[0]}.block.{i}", out)
        )
    target_rows = (args.size // 16) ** 2
    pipe.transformer.proj_out.register_forward_hook(
        lambda module, inputs, out: compare(f"dit.{step[0]}.output", out[:, -target_rows:])
    )
    for i, block in enumerate(pipe.vae.decoder.up_blocks):
        block.register_forward_pre_hook(input_hook(
            lambda i=i: "vae.decoder.mid" if i == 0 else f"vae.decoder.block.{i - 1}",
            channel_first=True,
        ), with_kwargs=True)
        block.register_forward_hook(
            lambda module, inputs, out, i=i: compare(f"vae.decoder.block.{i}", out, True)
        )
    for i, block in enumerate(pipe.vae.encoder.down_blocks):
        block.register_forward_pre_hook(input_hook(
            lambda i=i: "vae.encoder.input" if i == 0 else f"vae.encoder.block.{i - 1}",
            channel_first=True, compare_input=(i == 0),
        ), with_kwargs=True)
        block.register_forward_hook(
            lambda module, inputs, out, i=i: compare(f"vae.encoder.block.{i}", out, True)
        )
    pipe.vae.decoder.conv_out.register_forward_hook(
        lambda module, inputs, out: compare("vae.decoded", out, True)
    )

    def callback(pipeline, index, timestep, values):
        compare(f"latent.{index}", values["latents"])
        step[0] = index + 1
        return values

    noise = np.fromfile(args.native / "noise.f32", dtype=np.float32).reshape(1, target_rows, 64)
    records["reference"]["initial_noise_sha256"] = hashlib.sha256(noise.tobytes()).hexdigest()
    latent = torch.from_numpy(noise).to(device="cpu", dtype=torch.float32)
    kwargs = {}
    if args.image:
        kwargs["image"] = Image.open(args.image)
    with torch.inference_mode():
        result = pipe(
            prompt=args.prompt, width=args.size, height=args.size,
            num_inference_steps=args.steps, latents=latent,
            output_type="latent" if args.skip_decode else "pil",
            callback_on_step_end=callback, **kwargs
        )
    if not args.skip_decode:
        result.images[0].save(args.output / "image.png")
        native_image = args.native / "image.png"
        if native_image.exists():
            a = np.asarray(result.images[0].convert("RGBA"), dtype=np.float64)
            with Image.open(native_image) as image:
                b = np.asarray(image.convert("RGBA"), dtype=np.float64)
            if a.shape != b.shape:
                records["png"] = {"shape_mismatch": [list(b.shape), list(a.shape)]}
            else:
                mse = float(np.mean((a - b) ** 2))
                records["png"] = {"exact": mse == 0,
                                  "psnr_db": float(10 * np.log10(255 ** 2 / mse)) if mse else None}
    compare("sigmas", pipe.scheduler.sigmas)
    # Isolate the flow update from denoiser drift. A full dump includes the
    # native velocity as well as the input to each Euler step.
    previous = noise.reshape(-1)
    for i in range(args.steps):
        velocity = args.native / f"dit.{i}.output.f32"
        latent_file = args.native / f"latent.{i}.f32"
        if velocity.exists():
            prediction = np.fromfile(velocity, dtype="<f4").reshape(previous.shape)
            dt = np.float32((pipe.scheduler.sigmas[i+1] - pipe.scheduler.sigmas[i]).item())
            expected = previous + dt * prediction
            compare(f"flow.{i}", torch.from_numpy(expected), native_name=f"latent.{i}")
        if latent_file.exists():
            previous = np.fromfile(latent_file, dtype="<f4").reshape(previous.shape)

    if args.teacher_force:
        def boundary(name):
            shape = shapes[name]
            value = np.fromfile(args.native / f"{name}.f32", dtype="<f4").reshape(shape)
            return torch.from_numpy(value)

        phases = phases_from_positions(boundary("dit.positions").reshape(-1, 3))
        limits = boundary("dit.key_limits").reshape(-1).long()
        prefix = len(limits) - target_rows
        cache = {}
        with torch.inference_mode():
            for i in range(args.steps):
                mod = boundary(f"dit.{i}.modulation")
                width = mod.numel() // 8
                for index, layer in enumerate(pipe.transformer.transformer_blocks):
                    prev = "input" if index == 0 else f"block.{index-1}"
                    x = boundary(f"dit.{i}.{prev}").reshape(-1, width)
                    y, cache[index] = diffusion_block(
                        x, mod, layer, phases if i == 0 else phases[prefix:],
                        prefix if i == 0 else 0, limits if i == 0 else None,
                        cache.get(index),
                    )
                    name = f"dit.{i}.block.{index}"
                    compare(f"definition.{name}", y, native_name=name)

    tokenizer_ids = pipe.processor.tokenizer.encode(args.prompt)
    native_ids = [int(x) for x in (args.native / "tokens.txt").read_text().split()]
    records["tokenizer"] = {"exact": tokenizer_ids == native_ids}
    records["system_drop"] = pipe._drop_idx
    failures = []
    for name, record in records.items():
        if not isinstance(record, dict):
            continue
        if "shape_mismatch" in record:
            failures.append(f"{name}: shape mismatch")
        if "relative_l2" in record and not np.isfinite(record["relative_l2"]):
            failures.append(f"{name}: nonfinite result")
    for i in range(args.steps):
        if f"latent.{i}" not in records:
            failures.append(f"missing latent for step {i}")
    if tokenizer_ids != native_ids:
        failures.append("tokenizer mismatch")
    if records.get("sigmas", {}).get("max_abs", 1) != 0:
        failures.append("flow schedule mismatch")
    if args.teacher_force:
        for i in range(args.steps):
            for layer in range(len(pipe.transformer.transformer_blocks)):
                name = f"dit.{i}.block.{layer}"
                if name not in records or f"definition.{name}" not in records:
                    failures.append(f"missing matched block {name}")
            for suffix in ("input", "modulation", "output"):
                name = f"dit.{i}.{suffix}"
                if name not in records:
                    failures.append(f"missing matched boundary {name}")
    if args.production_report:
        baseline = json.loads(args.production_report.read_text())
        if baseline.get("reference") != records["reference"] or not baseline.get("validation", {}).get("structure_valid"):
            failures.append("production reference settings or structural checks differ")
        else:
            deltas = {}
            for name, record in records.items():
                if not isinstance(record, dict) or "relative_l2" not in record:
                    continue
                old = baseline.get(name, {})
                if old.get("elements") != record["elements"] or "relative_l2" not in old:
                    failures.append(f"missing matched production measurement for {name}")
                    continue
                deltas[name] = {key: record[key] - old[key] for key in ("relative_l2", "max_abs")}
            records["production_error_delta"] = deltas
    records["validation"] = {"structure_valid": not failures, "failures": failures}
    (args.output / "comparison.json").write_text(json.dumps(records, indent=2) + "\n")
    if failures:
        raise SystemExit("; ".join(failures))


if __name__ == "__main__":
    main()
