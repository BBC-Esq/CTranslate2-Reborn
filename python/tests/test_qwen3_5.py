"""Qwen3.5/3.8 dense (gated DeltaNet + gated attention) on a tiny model."""

import types

import numpy as np
import pytest

transformers = pytest.importorskip("transformers", minversion="5.22")
torch = pytest.importorskip("torch")

if not hasattr(transformers, "Qwen3_5TextConfig"):
    pytest.skip("This Transformers version has no Qwen3.5", allow_module_level=True)

import ctranslate2  # noqa: E402

from ctranslate2.converters.transformers import Qwen3_5Loader  # noqa: E402

VOCAB = 64
TOKENS = ["<pad>", "</s>", "<bos>", "<unk>"] + ["t%d" % i for i in range(4, VOCAB)]


def _config(**kwargs):
    params = dict(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        max_position_embeddings=2048,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 1, 1],
        },
        tie_word_embeddings=False,
    )
    params.update(kwargs)
    return transformers.Qwen3_5TextConfig(**params)


def _randomize(model, seed):
    # Make the DeltaNet gates and norms non-trivial so that every code path matters.
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            gate_or_norm = name.endswith(("A_log", "dt_bias")) or "norm" in name
            std = 0.5 if gate_or_norm else 0.15
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * std)


def _build(tmp_path, quantization="float32", **config_kwargs):
    torch.manual_seed(7)
    config = _config(**config_kwargs)
    model = transformers.Qwen3_5ForCausalLM(config).eval()
    _randomize(model, 11)
    spec = Qwen3_5Loader().get_model_spec(model)
    spec.register_vocabulary(TOKENS)
    spec.config.bos_token = "<bos>"
    spec.config.eos_token = "</s>"
    spec.config.unk_token = "<unk>"
    spec.config.layer_norm_epsilon = config.rms_norm_eps
    spec.validate()
    spec.optimize(quantization=quantization)
    spec.save(str(tmp_path))
    return tmp_path


def _generator(path, **kwargs):
    return ctranslate2.Generator(str(path), intra_threads=2, **kwargs)


def _devices():
    devices = ["cpu"]
    if ctranslate2.get_cuda_device_count():
        devices.append("cuda")
    if getattr(ctranslate2, "get_mps_device_count", lambda: 0)():
        devices.append("mps")
    return devices


@pytest.fixture(scope="module", params=_devices())
def tiny(tmp_path_factory, request):
    path = _build(tmp_path_factory.mktemp("qwen3_5"))
    return _generator(path, device=request.param, compute_type="float32")


def _prompt(n, offset=0):
    rng = np.random.RandomState(100 + n + offset)
    return [2] + [int(i) for i in rng.randint(4, VOCAB, size=n - 1)]


def _tokens(ids):
    return [TOKENS[i] for i in ids]


def _forward(generator, ids):
    logits = generator.forward_batch([_tokens(ids)])
    logits = logits.to_device(ctranslate2.Device.cpu).to(ctranslate2.DataType.float32)
    return np.asarray(logits)[0]


def _generate(generator, batch, length, **kwargs):
    results = generator.generate_batch(
        [_tokens(ids) for ids in batch],
        max_length=length,
        min_length=length,
        sampling_topk=1,
        include_prompt_in_result=False,
        **kwargs,
    )
    return [result.sequences_ids[0] for result in results]


def _assert_logits_close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_load_preserves_fp32_delta_weights(tmp_path, dtype):
    model = transformers.Qwen3_5ForCausalLM(_config())
    _randomize(model, 11)
    model.save_pretrained(tmp_path)
    cls = Qwen3_5Loader().get_model_class(model.config, type(model))
    loaded = cls.from_pretrained(tmp_path, dtype=dtype)
    original = model.model.layers[0].linear_attn
    actual = loaded.model.layers[0].linear_attn
    assert actual.in_proj_qkv.weight.dtype == dtype
    torch.testing.assert_close(actual.norm.weight, original.norm.weight, rtol=0, atol=0)
    torch.testing.assert_close(actual.A_log, original.A_log, rtol=0, atol=0)


def test_zero_centered_rmsnorm():
    model = transformers.Qwen3_5ForCausalLM(_config()).bfloat16()
    # Adding 1 before BF16 conversion would round this adjustment away.
    with torch.no_grad():
        model.model.norm.weight.fill_(0.001)
    decoder = Qwen3_5Loader().get_model_spec(model).decoder
    assert decoder.layer_norm.layer_norm_use_residual is True
    torch.testing.assert_close(decoder.layer_norm.gamma, model.model.norm.weight)
    assert decoder.layer[0].linear_attention.norm.layer_norm_use_residual is not True


def test_spec_layout():
    model = transformers.Qwen3_5ForCausalLM(_config()).eval()
    layers = Qwen3_5Loader().get_model_spec(model).decoder.layer
    is_linear = [not isinstance(layer.linear_attention, str) for layer in layers]
    assert is_linear == [True, True, True, False]
    assert not hasattr(layers[0], "self_attention")
    assert layers[3].self_attention.output_gate is True
    assert layers[3].self_attention.rotary_dim == 8
    # [qkv | z | b | a] and [q | k | v | gate] fused projections.
    linear_in_proj = layers[0].linear_attention.in_proj
    assert tuple(linear_in_proj.weight.shape) == (2 * 16 + 32 + 32 + 4 + 4, 32)
    full_in_proj = layers[3].self_attention.linear[0]
    assert tuple(full_in_proj.weight.shape) == (64 + 32 + 32 + 64, 32)


@pytest.mark.parametrize("length", [1, 7, 100])
def test_causal_prefix_logits(tiny, length):
    ids = _prompt(length)
    extended = _forward(tiny, ids + _prompt(5))
    _assert_logits_close(extended[:length], _forward(tiny, ids))


def test_padded_batch_logits(tiny):
    # Right padding must not leak into the real positions of shorter sequences.
    batch = [_prompt(n, offset=k) for k, n in enumerate((3, 12, 7))]
    logits = tiny.forward_batch([_tokens(ids) for ids in batch])
    actual = np.asarray(logits.to_device(ctranslate2.Device.cpu))
    for row, ids in zip(actual, batch):
        _assert_logits_close(row[: len(ids)], _forward(tiny, ids))


@pytest.mark.parametrize("length", [1, 4, 40])
def test_greedy_generation_matches_full_forward(tiny, length):
    # Cached decode (conv history + delta state + KV cache) equals the full forward.
    ids = _prompt(length)
    sequence = _generate(tiny, [ids], 12)[0]
    logits = _forward(tiny, ids + sequence[:-1])
    np.testing.assert_array_equal(sequence, logits[length - 1 :].argmax(axis=-1))


def test_mixed_length_batch_generation(tiny):
    batch = [_prompt(n, offset=k) for k, n in enumerate((2, 9, 5))]
    expected = [_generate(tiny, [ids], 8)[0] for ids in batch]
    assert _generate(tiny, batch, 8) == expected


def test_beam_search_keeps_state_per_beam(tiny):
    # With beams the recurrent state must be reordered with the hypotheses: rescoring
    # each returned hypothesis with a full forward pass must give the reported score.
    ids = _prompt(6)
    result = tiny.generate_batch(
        [_tokens(ids)],
        beam_size=3,
        num_hypotheses=3,
        max_length=7,
        length_penalty=0,
        return_scores=True,
        return_end_token=True,
        include_prompt_in_result=False,
    )[0]
    for sequence, score in zip(result.sequences_ids, result.scores):
        logits = torch.tensor(_forward(tiny, ids + sequence)).log_softmax(-1)
        expected = sum(
            float(logits[len(ids) - 1 + i, token]) for i, token in enumerate(sequence)
        )
        assert score == pytest.approx(expected, abs=2e-3)


def test_static_prompt_cache_matches(tiny):
    ids = _prompt(10)
    plain = _generate(tiny, [ids], 6)
    for _ in range(2):  # Second call reads the cached state.
        cached = _generate(
            tiny,
            [ids[6:]],
            6,
            static_prompt=_tokens(ids[:6]),
            cache_static_prompt=True,
        )
        assert cached == plain


def test_unsupported_layer_type_is_rejected():
    model = transformers.Qwen3_5ForCausalLM(_config()).eval()
    model.config.layer_types[0] = "unknown"
    with pytest.raises(NotImplementedError):
        Qwen3_5Loader().get_model_spec(model)


# Used both as stored quantizations and as requested compute types.
_DTYPES = (
    "float32",
    "float16",
    "bfloat16",
    "int8",
    "int8_float32",
    "int8_float16",
    "int8_bfloat16",
    "int16",
)


@pytest.mark.parametrize(
    "device,quantization,compute_type",
    [
        (device, quantization, compute_type)
        for device in _devices()
        for quantization in _DTYPES
        for compute_type in sorted(ctranslate2.get_supported_compute_types(device))
    ],
)
def test_dtype_matrix(tmp_path, device, quantization, compute_type):
    """Check forward and generation for each supported compute type."""
    path = _build(tmp_path, quantization=quantization)
    generator = _generator(path, device=device, compute_type=compute_type)
    ids = _prompt(24)
    actual = _forward(generator, ids)
    assert actual.shape == (len(ids), VOCAB)
    assert np.isfinite(actual).all()
    assert len(_generate(generator, [ids[:5]], 8)[0]) == 8


def _unpack_awq(qweight, qzeros, scales, version, group_size):
    """Returns the float weight [outputs, inputs] of packed AWQ tensors."""

    def unpack(words, order):
        return torch.stack([(words >> (4 * i)) & 15 for i in order], dim=-1).flatten(-2)

    if version == "gemm":
        # Each word holds 8 outputs.
        order = (0, 4, 1, 5, 2, 6, 3, 7)
        weight, zeros = unpack(qweight, order), unpack(qzeros, order)
        groups = torch.arange(weight.shape[0]) // group_size
        return ((weight - zeros[groups]) * scales[groups]).T.contiguous()
    # Each word holds 8 inputs.
    weight, zeros = unpack(qweight, range(8)), unpack(qzeros, range(8))
    groups = torch.arange(weight.shape[1]) // group_size
    return (weight - zeros[:, groups]) * scales[:, groups]


@pytest.mark.skipif(
    not ctranslate2.get_cuda_device_count(), reason="The AWQ kernels require CUDA"
)
@pytest.mark.parametrize("version,group_size", [("gemm", 32), ("gemv", 64)])
def test_awq_matches_unpacked_weights(tmp_path, version, group_size):
    import json

    from safetensors.torch import save_file

    config = _config(
        hidden_size=128,
        intermediate_size=256,
        head_dim=32,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
    )
    model = transformers.Qwen3_5ForCausalLM(config).eval()
    _randomize(model, 11)
    generator = torch.Generator().manual_seed(5)
    skipped = ("in_proj_a", "in_proj_b", "lm_head")
    tensors = {k: v.half().contiguous() for k, v in model.state_dict().items()}
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear) or name.endswith(skipped):
            continue
        outputs, inputs = module.weight.shape
        groups = inputs // group_size
        if version == "gemm":
            shapes = (inputs, outputs // 8), (groups, outputs // 8), (groups, outputs)
        else:
            # The zero points are padded to 2 words for the kernel.
            shapes = (outputs, inputs // 8), (outputs, 2), (outputs, 16)
        qweight, qzeros = [
            torch.randint(-(2**31), 2**31, shape, generator=generator).int()
            for shape in shapes[:2]
        ]
        scales = (torch.rand(shapes[2], generator=generator) * 0.02 + 0.005).half()
        del tensors[name + ".weight"]
        tensors[name + ".qweight"] = qweight
        tensors[name + ".qzeros"] = qzeros
        tensors[name + ".scales"] = scales
        module.weight.data = _unpack_awq(
            qweight, qzeros, scales.float(), version, group_size
        )

    # Transformers ignores the MTP layers of the released checkpoints.
    tensors["mtp.layers.0.mlp.down_proj.qweight"] = torch.zeros(8, 8, dtype=torch.int32)

    awq_path, float_path = tmp_path / "awq", tmp_path / "float"
    config.save_pretrained(awq_path)
    values = json.loads((awq_path / "config.json").read_text())
    values["quantization_config"] = {
        "quant_method": "awq",
        "format": version,
        "bits": 4,
        "group_size": group_size,
    }
    values["architectures"] = ["Qwen3_5ForCausalLM"]
    (awq_path / "config.json").write_text(json.dumps(values))
    save_file(tensors, awq_path / "model.safetensors", metadata={"format": "pt"})
    model.save_pretrained(float_path)

    class Converter(ctranslate2.converters.TransformersConverter):
        def load_tokenizer(self, *args, **kwargs):
            tokenizer = types.SimpleNamespace(
                get_vocab=lambda: {token: i for i, token in enumerate(TOKENS)},
                bos_token="<bos>",
                pad_token="<pad>",
                eos_token="</s>",
                unk_token="<unk>",
            )
            return tokenizer

    Converter(str(awq_path)).convert(str(tmp_path / "awq-ct2"))
    Converter(str(float_path)).convert(str(tmp_path / "float-ct2"))
    ids = [_prompt(21), _prompt(1100)]  # Long inputs use another kernel.

    def _run(name, compute_type):
        generator_ = _generator(
            tmp_path / name, device="cuda", compute_type=compute_type
        )
        return [_forward(generator_, prompt) for prompt in ids]

    expected = _run("float-ct2", "float32")
    float16 = _run("float-ct2", "float16")
    awq = _run("awq-ct2", "default")
    for actual, half, reference in zip(awq, float16, expected):
        # The AWQ kernels run in FP16, so they round like the FP16 model does.
        rounding = np.sqrt(np.mean((half - reference) ** 2))
        error = np.sqrt(np.mean((actual - reference) ** 2))
        assert error < 2 * rounding
