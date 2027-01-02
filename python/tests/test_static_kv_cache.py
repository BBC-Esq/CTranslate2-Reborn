"""The static KV cache gives the results of the default one; no checkpoint downloads required."""

import numpy as np
import pytest
import test_utils

from test_gemma_conversion import _make_gemma_case

import ctranslate2


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    # One layer with a sliding window, which becomes a ring, and one with the full context.
    return _make_gemma_case(
        3, tmp_path_factory, sliding_window=20, max_position_embeddings=1024
    )[-1]


PROMPTS = [
    ["<bos>"] + ["t%d" % (4 + (i * 7) % 60) for i in range(length)]
    for length in (30, 12, 45)
]


def _assert_same_results(generator, prompts, **options):
    expected = generator.generate_batch(prompts, **options)
    results = generator.generate_batch(prompts, static_kv_cache=True, **options)
    assert len(results) == len(expected)
    for result, reference in zip(results, expected):
        assert result.sequences_ids == reference.sequences_ids
        assert result.scores == pytest.approx(reference.scores, abs=1e-2)
    # The next generation must not be affected by the static cache.
    again = generator.generate_batch(prompts, **options)
    assert [r.sequences_ids for r in again] == [r.sequences_ids for r in expected]


@test_utils.on_available_devices
@pytest.mark.parametrize("include_prompt", [False, True])
@pytest.mark.parametrize(
    "options",
    [
        # More tokens than a block of positions.
        dict(max_length=300, min_length=300),
        # Batches that finish at different steps.
        dict(max_length=60, end_token=[9, 17, 25, 33, 41, 49, 57]),
        dict(max_length=40, min_length=40, beam_size=3, num_hypotheses=2),
        dict(
            max_length=30,
            min_length=30,
            num_hypotheses=3,
            return_alternatives=True,
        ),
    ],
    ids=["greedy", "end_tokens", "beam", "alternatives"],
)
def test_static_kv_cache_matches_default(model_path, device, include_prompt, options):
    generator = ctranslate2.Generator(
        str(model_path), device=device, compute_type="float32"
    )
    _assert_same_results(
        generator,
        PROMPTS,
        include_prompt_in_result=include_prompt,
        return_scores=True,
        **options,
    )


@test_utils.on_available_devices
@pytest.mark.parametrize("static_length", [8, 40])
def test_static_kv_cache_shares_cached_static_prompt(model_path, device, static_length):
    generator = ctranslate2.Generator(
        str(model_path), device=device, compute_type="float32"
    )
    static_prompt = ["<bos>"] + ["t%d" % (5 + i % 50) for i in range(static_length)]
    options = dict(
        static_prompt=static_prompt,
        include_prompt_in_result=False,
        max_length=50,
        min_length=50,
    )
    prompts = [prompt[1:] for prompt in PROMPTS]
    first = generator.generate_batch(prompts, static_kv_cache=True, **options)
    for static_kv_cache in (False, True, False):
        results = generator.generate_batch(
            prompts, static_kv_cache=static_kv_cache, **options
        )
        assert [r.sequences_ids for r in results] == [r.sequences_ids for r in first]


@test_utils.on_available_devices
def test_static_kv_cache_generate_tokens(model_path, device):
    generator = ctranslate2.Generator(
        str(model_path), device=device, compute_type="float32"
    )
    steps = [
        list(
            generator.generate_tokens(
                PROMPTS[0],
                max_length=280,
                min_length=280,
                return_log_prob=True,
                static_kv_cache=static_kv_cache,
            )
        )
        for static_kv_cache in (False, True)
    ]
    assert len(steps[0]) == 280
    assert [s.token_id for s in steps[1]] == [s.token_id for s in steps[0]]
    np.testing.assert_allclose(
        [s.log_prob for s in steps[1]], [s.log_prob for s in steps[0]], atol=1e-3
    )
