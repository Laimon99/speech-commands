"""Export just the pinned e05 inference graph. Never load a model from user input."""

import shutil
from pathlib import Path

import numpy as np
import onnx
import tensorflow as tf
from onnx import TensorProto, helper, numpy_helper

from fdl_speech_commands.audit import verify_model_files
from fdl_speech_commands.constants import LABELS, PROJECT_ROOT, WORK_ROOT
from fdl_speech_commands.inference import load_inference_artifacts
from fdl_speech_commands.utils import write_json

HERE = Path(__file__).resolve().parent
SITE = WORK_ROOT / "browser" / "site"
DIST = WORK_ROOT / "browser-tools/node_modules/onnxruntime-web/dist"


def export_graph(model, cfg):
    """Single clip. The browser computes a real FFT, the graph starts at power."""
    nodes, initializers = [], []

    def const(name, values, dtype=np.float32):
        initializers.append(numpy_helper.from_array(np.asarray(values, dtype=dtype), name))
        return name

    def op(kind, out, *inputs, **attrs):
        nodes.append(helper.make_node(kind, inputs, [out], name=out, **attrs))
        return out

    mel = tf.signal.linear_to_mel_weight_matrix(
        cfg.mel_bins, cfg.fft_length // 2 + 1, cfg.sample_rate, cfg.lower_hertz, cfg.upper_hertz
    ).numpy()
    eps = tf.keras.backend.epsilon()
    x = op("MatMul", "mel", "power", const("filterbank", mel))
    x = op("Add", "floored", x, const("epsilon", eps))
    x = op("Log", "log_mel", x)
    mean, variance, _ = model.get_layer("training_set_normalization").get_weights()
    x = op("Sub", "centred", x, const("mean", mean))
    x = op("Div", "normalised", x, const("std", max(np.sqrt(variance), eps)))
    x = op("Reshape", "nchw", x, const("image", [1, 1, 98, 40], np.int64))
    for name in ("stem", "conv_2"):
        (kernel,) = model.get_layer(f"{name}_conv").get_weights()
        pad = kernel.shape[0] // 2
        x = op(
            "Conv",
            f"{name}_conv",
            x,
            const(f"{name}_w", kernel.transpose(3, 2, 0, 1)),
            pads=[pad] * 4,
        )
        bn = model.get_layer(f"{name}_bn")
        params = [const(f"{name}_bn_{i}", w) for i, w in enumerate(bn.get_weights())]
        x = op("BatchNormalization", f"{name}_bn", x, *params, epsilon=bn.epsilon)
        x = op("Relu", f"{name}_relu", x)
        x = op("MaxPool", f"{name}_pool", x, kernel_shape=[2, 2], strides=[2, 2])

    # Flatten frequency and channels in Keras order. ONNX uses time-major sequences.
    x = op("Transpose", "nhwc", x, perm=[0, 2, 3, 1])
    x = op("Reshape", "sequence", x, const("seq_shape", [24, 1, 640], np.int64))
    gru = model.get_layer("bidirectional_gru")
    directions = (gru.forward_layer, gru.backward_layer)
    if not all(layer.reset_after for layer in directions):
        raise ValueError("This exporter requires reset-after GRUs")
    # Both use z,r,h. Input and recurrent biases are distinct, in that order.
    kernels, recurrent, biases = zip(*(layer.get_weights() for layer in directions), strict=True)
    x = op(
        "GRU",
        "directions",
        x,
        const("W", np.stack(kernels).transpose(0, 2, 1)),
        const("R", np.stack(recurrent).transpose(0, 2, 1)),
        const("B", np.stack(biases).reshape(2, 384)),
        hidden_size=64,
        direction="bidirectional",
        linear_before_reset=1,
    )
    x = op("Reshape", "joined", x, const("concat_shape", [24, 128], np.int64))
    x = op("ReduceMean", "pooled", x, axes=[0], keepdims=1)
    weights, bias = model.get_layer("command_logits").get_weights()
    x = op("Gemm", "logits", x, const("dense", weights), const("bias", bias))
    op("Softmax", "probabilities", x, axis=1)
    graph = helper.make_graph(
        nodes,
        "e05_logmel_crnn_aug",
        [helper.make_tensor_value_info("power", TensorProto.FLOAT, [98, 257])],
        [
            helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [1, len(LABELS)]),
            helper.make_tensor_value_info("log_mel", TensorProto.FLOAT, [98, 40]),
        ],
        initializer=initializers,
    )
    result = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(result, full_check=True)
    return result


def resampler(rate: int, radius: int = 512) -> np.ndarray:
    """Tabulate the pinned soxr HQ response for each rational output phase."""
    import math

    import soxr

    factor = math.gcd(rate, 16000)
    up, down = 16000 // factor, rate // factor
    # Moving an input impulse by 'down' samples moves the result by 'up'.
    # Measure just one period far from the edges, then align taps for each phase.
    origin = (radius // down + 3) * down
    impulse = np.zeros(2 * origin, np.float32)
    responses = []
    for position in range(origin, origin + down):
        impulse[position] = 1
        responses.append(soxr.resample(impulse, rate, 16000, quality="HQ"))
        impulse[position] = 0
    phase = np.arange(up)[:, None]
    source = (phase * down // up) + np.arange(-radius, radius + 1)
    output = phase + (origin // down - source // down) * up
    return np.stack(responses)[source % down, output]


def main():
    verify_model_files()
    model, config = load_inference_artifacts()
    SITE.mkdir(parents=True, exist_ok=True)
    onnx.save(export_graph(model, config.features), SITE / "command.onnx")
    tf.signal.hann_window(480, periodic=True).numpy().astype("<f4").tofile(SITE / "hann.bin")
    write_json(SITE / "labels.json", LABELS)
    filters = [resampler(rate) for rate in (8000, 44100, 48000)]
    np.vstack(filters).astype("<f4").tofile(SITE / "filters.bin")
    for name in ("ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"):
        shutil.copyfile(DIST / name, SITE / name)
    # Preserve the line endings of the published notice regardless of Git settings.
    (SITE / "code-license.txt").write_text(
        (PROJECT_ROOT / "LICENSE").read_text(encoding="utf-8"), encoding="utf-8", newline="\r\n"
    )
    font = WORK_ROOT / "browser-tools/node_modules/@fontsource-variable/inter"
    shutil.copyfile(font / "files/inter-latin-wght-normal.woff2", SITE / "inter.woff2")
    shutil.copyfile(font / "LICENSE", SITE / "inter-license.txt")
    artifacts = PROJECT_ROOT / "artifacts"
    audio = artifacts / "runs/e05_logmel_crnn_aug/evaluation_testing/qualitative_audio"
    shutil.copyfile(artifacts / "demo/stop_scv1-027920.wav", SITE / "stop.wav")
    shutil.copyfile(audio / "uncertain_correct_scv1-026407.wav", SITE / "up.wav")
    shutil.copyfile(audio / "high_confidence_error_scv1-026775.wav", SITE / "down.wav")
    for path in (HERE / "static").iterdir():
        if path.is_file():
            shutil.copyfile(path, SITE / path.name)
    print(f"Checked ONNX graph and built local runtime in {SITE}")


if __name__ == "__main__":
    main()
