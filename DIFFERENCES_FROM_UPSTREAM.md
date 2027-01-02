# Differences from upstream

CTranslate2-Reborn is upstream CTranslate2 4.9.5 plus the changes below, oldest first. Each one links to its commit.

## Speed (2026-10-14)

On an RTX 4090 under Windows, these make Whisper large-v3 about 2.3 times as fast, and Qwen3 and Gemma 3 text generation 2 to 4 times as fast at batch size 1. Most of the gain comes from the first change, which matters most on Windows (Linux hasn't been measured). Results don't change beyond floating-point rounding.

- [Skip cudaSetDevice in the CUDA allocators when the device is already current](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/ee745bc78072b70c7d04a9623ef5fa8dd4a9f6e3)
- [Normalize short rows with one warp per row in the CUDA RMSNorm](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/41ab1767544a2b6de5515c0a54884b0a5e1e7b11)
- [Compute softmax with one warp per row for rows of up to 1024 values on CUDA](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/2a47836cb62b9c46db84b3ae6ad0591818486239)
- [Rotate attention heads with one warp per row and vector loads on CUDA](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/cf0092e1182f82f9dce5f2f75178f31d44408937)
- [Attend with grouped-query keys and values without repeating their heads](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/ae5f7112511b865c07409934baad3e35a8682c20)
- [Keep the padding on the GPU when it is under 5% of the batch](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/83bc7c02f075c0c711faa1ecd314ff320497d487)
- [Split the fused QKV projection directly into heads](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/1f1828d71b2ded6042c5cdd8b0f359168e6bc944)
- [Normalize and rotate query and key heads in one pass on CUDA](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/59bac27c7fe42dc146218ba6204d68843116a11d)
- [Apply the gated activation of feed-forward networks in one pass](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/fae9a27f406729d4915d369a73939b0a73401e2a)
- [Compute softmax with one block per row for rows of up to 8192 values on CUDA](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/526c21abb7d2bb1bf32dea94e28f0b9f5777e2c9)
- [Concatenate along inner axes with one kernel on CUDA](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/7b994f3b960663a10ebf593cf111dbe287c5f1d1)

## Gemma 3 fix (2026-10-15)

- [Fix Gemma 3 sliding window attention](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/c0adafd17574750fdf61b9ef883ea77e6a0a0dba)

Prompts longer than the sliding window no longer give degenerate output that varies from run to run. Since 4.9.1, upstream's converter has the same fix as this fork's had for the RoPE and score scaling of Gemma 3 4B, 12B and 27B, so only the sliding window fix remains; models converted with an older upstream converter need to be converted again.

## Packaging (2026-10-15)

- [Run the CI workflow only when started from the Actions tab](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/d1ca088d4e428669ccab45855073ad96c3214e1e)
- [Publish the Python package as ctranslate2-reborn](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/14c3026fd0c7a4e34ebc2d9b986a6df38ff1a373)
- [Add Blair Chintella to the copyright notice](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/05b92d0118bd011aea9ed620c2b64efcde35c6e0)

## Documentation (2026-10-15)

- [Replace the README with a short description of the fork](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/e8a196ace6de195375acd2ff708e8b0ec55798ae)
- [Remove upstream's contributing guide, release checklist and security policy](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/734d65b6922ced5b12f11a063f30fd0821b76293)
- [Remove upstream's documentation website, examples and tools](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/3912b24f85bbfd31ff76c4c179cd8387520fd74d)

## Release pipeline (2026-10-15)

- [Read only the X.Y.Z part of the version in CMake](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/13f566cbd9c1d69d68956d03c725f1516ce70ccf)
- [Ignore the egg-info folder under the package's new name](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/3eff900ffa0c99bf9ca3b86a70b271f48a1940e2)
- [Run the release jobs when a GitHub release is published](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/1fbdbc2fc2fb1798db6f1858d0c1bb18af88dbaa)
- [Publish to PyPI with Trusted Publishing](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/013d170d53d1bf3bd1ee295f3a57a97081902896)
- [Push the Docker images to the fork's GitHub registry](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/74adb1cb8953361bc1ba574982314a279534cfb9)
- [Set the version to 4.9.5.post1](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/919733c6a752bf345e89dceff5851841b254ff67)

## Wav2Vec2 test (2026-10-15)

Since 4.8.4, upstream has the same fix as this fork for Wav2Vec2 and Wav2Vec2-BERT models on Intel CPUs, where MKL packs their weights, so only the fork's test remains.

- [Test Wav2Vec2 on the CPU with MKL-packed weights](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/985cc2d02e737478bb46ab44d3a5cbe6a9121830)

## Docker images removed (2026-10-15)

- [Remove the Docker images and their CI job](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/df5e6414ac94b4736384a3f0abb8c05af4bf6a11)

## CUDA 13 (2026-10-16)

The wheels are built with CUDA 13.0.3 instead of 12.8. That drops GPUs older than Turing and needs NVIDIA driver 580 or newer, and `pip install ctranslate2-reborn[cuda]` also installs cuBLAS 13. The wheels also include native code for Ada, Hopper and Blackwell GPUs; since upstream's 4.9.0 builds CUDA code with CMake's own CUDA support, the list of GPU architectures is set in the wheel build scripts.

- [Upgrade CCCL to 3.0.1 for CUDA 13 support](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/49d9bd399b24f7becc6b7bef2671e67203773f7f)
- [Find CUDA 13 DLLs on Windows](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/f5182414ebd264e22deecf67842e85503ec6adc4)
- [Build the CI wheels with CUDA 13.0.3](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/1d7d8665c4d4e8e9187a23f2e910e3bb8d8f51e5)
- [Add a cuda extra that installs cuBLAS from NVIDIA's pip packages](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/da214df89f2b7f1067330865180c128f99a30956)
- [Load cuBLAS from PyTorch's folder on Windows when the cuda extra is missing](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/a82a9ec845bd5928d7d69674bbfcc3f8ffe1ac54)
- [Prefer PyTorch's cuBLAS on Windows over NVIDIA's pip copy](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/9fb9f95cbf44c3f84b59d9d35be0c2a6df4e939a)

## Python 3.9 dropped (2026-10-16)

- [Drop Python 3.9](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/f6e1fa12553f5b45a798ecc28bc10b81991faac5)

## CUDA 12.8 wheels on GitHub releases (2026-10-17)

PyPI keeps the CUDA 13 wheels. Each GitHub release also gets CUDA 12.8 wheels for Linux and Windows, labeled `+cu128`, for GPUs older than Turing and NVIDIA drivers older than 580.

- [Build CUDA 12.8 wheels and attach them to GitHub releases](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/7cdf7b5eb5713d6094e7e70551233c5fd2cd0842)

## Empty batches (2026-10-18)

An empty batch no longer crashes the process on the CPU or raises misleading errors on CUDA: `Generator.forward_batch`, `Encoder.forward_batch`, Whisper's `encode` and `detect_language` and the Wav2Vec2 and Wav2Vec2-BERT encoders return empty outputs with the shape a non-empty call has.

- [Return empty outputs for empty batches instead of crashing](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/5b28ff5c20f677110dda2b6e1e18e84d31e9f904)
- [Test empty batches on every model type](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/b5398b083a9012b308e95593aa01bfc4096fc552)

## BERT-family converter tests (2026-10-18)

Since 4.9.1, upstream has the same fix as this fork for converting BERT, RoBERTa, XLM-RoBERTa and CamemBERT models with Transformers 5, so only the fork's tests remain.

- [Test the BERT-family converters on tiny models](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/9a8b67d560e01e9eadd7f5491ee8d17fa29d844f)

## Qwen3-Embedding (2026-10-18)

Qwen3-Embedding models, and other Qwen3-based embedding models such as Yuan-embedding-2.0-en and harrier-oss-v1-0.6b, convert with `--model_type Qwen3Embedding` and run with `ctranslate2.Encoder`, whose `pooler_output` is each text's last-token embedding, unnormalized. Models that add layers to Qwen3 are refused instead of being converted without them.

- [Add Qwen3-Embedding support (decoder-as-encoder)](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/673b6d8cc0066c3561c8a44a83e63eac298e8025)
- [Return last-token pooled output for decoder-based encoders](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/14a265287d335c7fc3ea8d8bc60988e37a5549a1)
- [Format the Qwen3-Embedding loader with black](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/0491c1227d885e5074185f1c6984a703e61bd9ba)
- [Skip packing the output projection when loading a decoder for an encoder](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/becd549fa7df7284c04be6b8dc3b466f159d60ef)
- [Return empty outputs for an empty batch in decoder-based encoders](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/1e45d3cbd8c7279f7406d2b5d478b83e3ad82d75)
- [Test Qwen3-Embedding conversion of both checkpoint layouts](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/3ae53868e093bf08ba69cfe260a5ae97c9ce87f3)
- [Refuse to convert Qwen3 models that add layers as Qwen3Embedding](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/dbb4485f8c16cc5c6b2b0bab9aa977bd8e85b4ee)
- [Test an empty batch on a Qwen3-Embedding model](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/76acfbe521b82ce6cf918af440d3003c9db91620)

## Apple Metal backend (2026-11-11)

Upstream's 4.9.0 adds an experimental backend for Apple GPUs (the `mps` device). This fork's speed changes are written for CUDA and the CPU; on Metal, models run through upstream's code paths.

- [Keep upstream's code paths on Apple's Metal backend](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/b9fa19a237e20cba005c03a1593ddc9eb2db3fd8)

## Release gate (2026-11-11)

Upstream's 4.9.0 adds a release gate: before a release is published, CI compares the new wheels with the latest release on PyPI, on the CPU, and fails on worse accuracy or a confirmed 10% drop in speed. Here the gate compares with the last release of `ctranslate2-reborn` instead of upstream's, and runs when a GitHub release is published or the workflow is started from the Actions tab.

- [Compare the release gate with ctranslate2-reborn's last release](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/4c8ea26b2a84d682fcb00d9fe9d5cb64ff76b088)

## Installing with packages that depend on `ctranslate2` (2026-12-11)

Packages such as faster-whisper depend on upstream's `ctranslate2` package, so pip installs it next to this fork and one overwrites the other's files. Importing the module now warns when both are installed, and the README says how to fix the install.

- [Warn at import when upstream's ctranslate2 is also installed](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/8873bf7f499e93079d7aa830f0afbf4a1c65ab9c)
- [Explain in the README how to install with packages that depend on ctranslate2](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/2a281e31f4aa7ac456df5303f2299ee3e802a7ee)

## Softmax and Gemma attention windows on upstream 4.9.4 (2026-12-22)

Upstream's 4.9.4 fixes a 32-bit overflow in its softmax kernel for very large batches; the first change applies the same fix to this fork's two faster softmax kernels. Upstream's 4.9.4 also converts Gemma models with a window on each sliding layer and applies it by masking the scores of the whole prompt, which takes memory that grows with the square of the prompt length. With the second change, such models run through this fork's sliding window code instead (same results, measured against Hugging Face; on Gemma 3 4B with a 16,000-token prompt, about half the time and 7 GB less GPU memory). Converted models are the same as upstream's and run on both.

- [Compute row offsets in 64 bits in the softmax kernels for rows of up to 8192 values](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/631855b7f120068d67069d72070e29e7cdb14ed0)
- [Apply absolute attention windows of decoder layers with a trimmed cache](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/1118a8787f11ee7996df632067beea6e83818d86)

## Qwen3.5 and token id checks on upstream 4.9.5 (2026-12-29)

Upstream's 4.9.5 checks token ids before running a model; the first change adds the same check to Qwen3-Embedding models, which upstream doesn't have. Upstream's 4.9.5 also adds Qwen3.5, whose attention has an output gate; with the second change, this fork's faster split of the attention heads produces the gate too. OmniVoice models, also new in 4.9.5, need a special rounding and run through upstream's normalization and rotary kernels.

- [Check the token ids given to decoder-based encoders](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/de6cb895f3508e2dfb55479f15f89862a33bebb6)
- [Split the output gate of Qwen3.5 attention in the same pass as the heads](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/e3b2184e6a74b1897b33ba76401492156bf71f5a)

## Upstream fixes ahead of upstream's next release (2026-12-29)

Four AWQ changes from upstream's development branch that are not in an upstream release yet. Models whose attention layers have biases, such as Qwen2 and Qwen2.5, lost them when converted from an AWQ checkpoint and gave wrong output: convert them again. Phi-3 models in AWQ's GEMV format and AWQ conversion with Transformers 5 are fixed, upstream's faster AWQ kernels for CUDA are included (not measured here), AWQ models also run on AMD GPUs, and an NVIDIA GPU too old for AWQ gives a clear error. They leave this list when upstream releases them.

- [Preserve attention biases when converting AWQ models (#2289)](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/58048aea02abbe835d96380c72617faa40119fbc)
- [Split the Phi-3 AWQ gate_up_proj on the GEMV output axis (#2290)](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/570bd51a49ed5f848f544caf411ca7a44b401a33)
- [Fix AWQ conversion on Transformers 5 - #2303 (#2305)](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/1712cfe87cbefb0c93262a56c276fb5062b584c8)
- [AWQ: add ROCm support, speed up CUDA, and reject unsupported CUDA GPUs (#2297)](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/9d3092209185976600bc9fd26af0163f9e31c659)

Three fixes added on 2027-01-01, also from upstream's development branch. With `include_prompt_in_result=False`, a batch that contained a prompt of one token returned tokens of the longer prompts in their results. Requesting alternatives with a `min_alternative_expansion_prob` that no token reaches ended the process, and now returns no hypotheses. When one batch of a request fails, the others are now waited for before the error is raised.

- [Wait for already-submitted batch jobs before propagating exceptions (#2300)](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/d83c6d28ff381dc67ac68919a8f03bd415dfe3f0)
- [Fix crash with return_alternatives when no token reaches min_alternative_expansion_prob  (#2310)](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/b8b3d66445465b73e6ee3d5fce13cfd8a5db9418)
- [fix: exclude the prompt from the result when the batch has a prompt of length 1 (#2302)](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/5260e3ef200643699e266bf0f2edbc4bf7a8440f)

## AWQ models (2027-01-01)

Upstream needs GPTQModel or AutoAWQ to convert an AWQ model, and with Transformers 5 the conversion stopped or gave a model that failed on the GPU. The converter now reads AWQ files itself, with Transformers 4 or 5 and without either package, and gives a clear error for quantized models it can't convert. AWQ versions of Qwen3.5 and Qwen3.8 can be converted too; upstream's engine can't run those. So can AWQ versions of Gemma and Gemma 2. Larger Gemma models such as Gemma 3 4B returned only NaN with AWQ, because their values overflow float16; they now run in bfloat16 outside the AWQ layers.

- [Import GPTQModel before loading AWQ models on Transformers 5](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/46b6e2366209fc665f663f9c8289f995d0ca23d4) (replaced by the next commit)
- [Read AWQ checkpoints without GPTQModel or AutoAWQ](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/d90d9be36cd49ab365d039e2861ffcb40778674d)
- [Support AWQ checkpoints of Qwen3.5 and Qwen3.8](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/1ab6c6945d995f8a17504af8b387025dbf928f9c)
- [Reject AWQ checkpoints of architectures without AWQ support](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/244648e23ba5c189d18a26d825d0af03fb60853b)
- [Support AWQ checkpoints of Gemma and Gemma 2](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/2d62dbccf4da768740558bf4034b52989bcb84c2)
- [Run Gemma AWQ models in bfloat16 outside the AWQ layers](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/57028bb4aa5f96bcbd50e7285fe3ddb1a8cec3da)
- [Fix loading AWQ checkpoints of Phi-3 and Phi-4](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/a937f2bdc9ec5b8ca09597a3dc1a6d175f390d4d)
- [Accept unquantized and ignored layers in AWQ checkpoints](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/12985a3a65a746a02a48854640756c0dfc42c39e)
- [Fix int8 products rejected by cuBLAS 13.4](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/a23a0510650e675ec9f6446b1d9b97ba89e5029b)
- [Fix converting AWQ checkpoints of Gemma 4](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/636dc5d0371f62d9763a7075fb0a863a5bdd23a8)
- [Fix running Phi-3 and Phi-4 in 16-bit and int8 types](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/13f631f8b808daf89a0eb41d73865a0057c27e1a)
- [Read AWQ checkpoints with the layer names of GPTQModel 7](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/7f0c1944833d8c222f5d92d7700f725d09e4367b)
- [Fix the positions of Phi-3 and Phi-4 around their original maximum length](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/bb4b822e1015ea2c82d2ee2974fe2a80efa1b14c)
- [Fix AWQ layers whose values exceed the FP16 range](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/70113417cc4217fa93418c3084ac972d74c05768)
