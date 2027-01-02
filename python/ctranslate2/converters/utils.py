import numpy as np


def _bias_zeros(reference_bias, size):
    if isinstance(reference_bias, np.ndarray):
        return np.zeros([size], dtype=reference_bias.dtype)
    return reference_bias.new_zeros((size,))


def fuse_linear(spec, layers):
    if not layers:
        raise ValueError("Cannot fuse linear layers: at least one layer is required")

    if isinstance(layers[0].weight, np.ndarray):
        concatenate = np.concatenate
    else:
        import torch

        concatenate = torch.cat

    spec.weight = concatenate([layer.weight for layer in layers])

    reference_bias = None
    for layer in layers:
        if layer.has_bias():
            reference_bias = layer.bias
            break

    if reference_bias is not None:
        spec.bias = concatenate(
            [
                (
                    layer.bias
                    if layer.has_bias()
                    else _bias_zeros(reference_bias, layer.weight.shape[0])
                )
                for layer in layers
            ]
        )


def fuse_linear_prequant(spec, layers, axis):
    if not layers:
        raise ValueError("Cannot fuse linear layers: at least one layer is required")
    # AWQ checkpoints can leave some layers unquantized.
    quantized = [not isinstance(layer.weight_zero, str) for layer in layers]
    if not any(quantized):
        fuse_linear(spec, layers)
        return
    if not all(quantized):
        raise NotImplementedError(
            "Cannot fuse quantized and unquantized linear layers of the same block"
        )
    params = ["weight", "weight_scale", "weight_zero"]
    if isinstance(layers[0].weight, np.ndarray):
        concatenate = np.concatenate
    else:
        import torch

        concatenate = torch.cat

    for param in params:
        setattr(
            spec,
            param,
            concatenate([getattr(layer, param) for layer in layers], axis=axis),
        )

    reference_bias = None
    for layer in layers:
        if layer.has_bias():
            reference_bias = layer.bias
            break

    if reference_bias is not None:
        # Pre-quantized AWQ layers store the output features on the fused axis
        # (weight_scale has shape [in // group, out] for GEMM and [out, ...] for GEMV).
        spec.bias = concatenate(
            [
                (
                    layer.bias
                    if layer.has_bias()
                    else _bias_zeros(reference_bias, layer.weight_scale.shape[axis])
                )
                for layer in layers
            ]
        )


# Position in a packed AWQ GEMM word of each of its 8 outputs.
_AWQ_GEMM_POSITIONS = (0, 4, 1, 5, 2, 6, 3, 7)


def _permute_awq_gemm_outputs(packed, indices):
    """Reorders the outputs of a tensor that packs 8 of them in each 32-bit word."""
    import torch

    shifts = 4 * torch.tensor(_AWQ_GEMM_POSITIONS)
    values = (packed.unsqueeze(-1) >> shifts) & 0xF
    values = values.flatten(1)[:, indices].unflatten(1, (-1, 8)).to(torch.int64)
    words = (values << shifts).sum(-1)
    return torch.where(words >= 2**31, words - 2**32, words).to(packed.dtype)


def permute_linear_outputs(spec, permutation, quant_type):
    """Applies the same permutation to each block of outputs (e.g. to each head)."""
    from ctranslate2.specs import common_spec

    size = len(permutation)
    # AWQ checkpoints can leave some layers unquantized.
    packed = not isinstance(spec.weight_zero, str)
    gemm = packed and quant_type == common_spec.Quantization.AWQ_GEMM
    outputs = spec.weight_scale.shape[1] if gemm else spec.weight.shape[0]
    indices = [
        start + index for start in range(0, outputs, size) for index in permutation
    ]

    if gemm:
        spec.weight = _permute_awq_gemm_outputs(spec.weight, indices)
        spec.weight_zero = _permute_awq_gemm_outputs(spec.weight_zero, indices)
        spec.weight_scale = spec.weight_scale[:, indices]
    else:
        spec.weight = spec.weight[indices]
        if packed:
            spec.weight_zero = spec.weight_zero[indices]
            spec.weight_scale = spec.weight_scale[indices]

    if spec.has_bias():
        spec.bias = spec.bias[indices]


def permute_for_sliced_rotary(weight, num_heads, rotary_dim=None):
    """Permutes the weight to use the sliced rotary implementation."""
    if rotary_dim is not None:
        weight = weight.reshape(num_heads, weight.shape[0] // num_heads, -1)

        rotary_weight = weight[:, :rotary_dim]
        rotary_weight = permute_for_sliced_rotary(
            rotary_weight.reshape(num_heads * rotary_dim, -1), num_heads
        ).reshape(num_heads, rotary_dim, -1)

        weight[:, :rotary_dim] = rotary_weight

        return weight.reshape(-1, weight.shape[-1])

    return (
        weight.reshape(num_heads, weight.shape[0] // num_heads // 2, 2, weight.shape[1])
        .swapaxes(1, 2)
        .reshape(weight.shape[0], weight.shape[1])
    )


def smooth_activation(layer_norm, linear, activation_scales):
    """Applies the activation smoothing technique described in
    https://github.com/mit-han-lab/smoothquant.
    """
    if not isinstance(linear.weight, np.ndarray):
        linear_weight = linear.weight.numpy()
        activation_scales = activation_scales.numpy()
    else:
        linear_weight = linear.weight

    weight_scales = np.amax(np.absolute(linear_weight), axis=0)
    weight_scales = np.maximum(weight_scales, 1e-5)

    activation_scales = activation_scales.astype(weight_scales.dtype)

    scales = np.sqrt(activation_scales / weight_scales)
    scales = np.maximum(scales, 1e-5)

    if not isinstance(linear.weight, np.ndarray):
        import torch

        scales = torch.from_numpy(scales)

    layer_norm.gamma /= scales
    layer_norm.beta /= scales

    linear.weight *= scales.reshape(1, -1)


def raise_unsupported(reasons):
    message = (
        "The model you are trying to convert is not supported by CTranslate2. "
        "We identified the following reasons:\n"
    )
    for reason in reasons:
        message += "\n- " + reason
    raise ValueError(message)


class ConfigurationChecker:
    def __init__(self):
        self._unsupported_reasons = []

    def __call__(self, assert_condition, error_message):
        if not assert_condition:
            self._unsupported_reasons.append(error_message)

    def validate(self):
        if self._unsupported_reasons:
            raise_unsupported(self._unsupported_reasons)
