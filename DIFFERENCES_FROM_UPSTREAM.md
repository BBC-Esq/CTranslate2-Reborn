# Differences from upstream

CTranslate2-Reborn is upstream CTranslate2 4.9.2 plus the changes below, oldest first. Each one links to its commit.

## Speed (2026-10-14)

On an RTX 4090 under Windows, these make Whisper large-v3 about 2.3 times as fast, and Qwen3 and Gemma 3 text generation 2 to 4 times as fast at batch size 1. Most of the gain comes from the first change, which matters most on Windows (Linux hasn't been measured). Results don't change beyond floating-point rounding.

- [Skip cudaSetDevice in the CUDA allocators when the device is already current](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/14af14d4fa498a1f50925413f8a067332b5a04d8)
- [Normalize short rows with one warp per row in the CUDA RMSNorm](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/022bd144013bb1aa75abd69d98190ae2c2835cbf)
- [Compute softmax with one warp per row for rows of up to 1024 values on CUDA](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/b882985455b0abeaec8bf1ee107acfe0162024c8)
- [Rotate attention heads with one warp per row and vector loads on CUDA](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/7ac9cb6f08036bc3098c33ad8b416a3c86f44994)
- [Attend with grouped-query keys and values without repeating their heads](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/f6aefbd6cea6c314fdd9881007631a2ce46f623d)
- [Keep the padding on the GPU when it is under 5% of the batch](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/33bb302fa65987c919bdc85b9519cd7435cf0a8c)
- [Split the fused QKV projection directly into heads](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/772a6e50424fef2cc3af998433ee757ecd2c6ce6)
- [Normalize and rotate query and key heads in one pass on CUDA](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/693503564406e94c6028fe942d561192537807a8)
- [Apply the gated activation of feed-forward networks in one pass](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/9bda3c5426a32648edaa058b3a418d3a76494057)
- [Compute softmax with one block per row for rows of up to 8192 values on CUDA](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/5e5866c835099bcc2375b6c6a2396a0bc65a7fcc)
- [Concatenate along inner axes with one kernel on CUDA](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/fe1320a6f1d4b1dab94534490cb1ab4df17ca0ad)

## Gemma 3 fix (2026-10-15)

- [Fix Gemma 3 sliding window attention](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/8a79f6567d7c4054d05fca249004344ee3ea21f8)

Prompts longer than the sliding window no longer give degenerate output that varies from run to run. Since 4.9.1, upstream's converter has the same fix as this fork's had for the RoPE and score scaling of Gemma 3 4B, 12B and 27B, so only the sliding window fix remains; models converted with an older upstream converter need to be converted again.

## Packaging (2026-10-15)

- [Run the CI workflow only when started from the Actions tab](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/11e4b452e91d58987fe72f1711da6fa227d19991)
- [Publish the Python package as ctranslate2-reborn](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/d96596fe45ff2ab5114cac4f6aa2148008db9821)
- [Add Blair Chintella to the copyright notice](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/f0986059997e25bdbe022deafd61d84fb300ccd2)

## Documentation (2026-10-15)

- [Replace the README with a short description of the fork](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/794e4e8bfa96cb1550f7871b3c112930099c3b17)
- [Remove upstream's contributing guide, release checklist and security policy](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/7088f313b553cc1878cf202e44a5e21fac6a0c9d)
- [Remove upstream's documentation website, examples and tools](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/46f0efb2df38d4e45f81629bc26fb7149ad27cb7)

## Release pipeline (2026-10-15)

- [Read only the X.Y.Z part of the version in CMake](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/52686102f5f0f3a1ecf84fec32fedaa7d5ebb5d9)
- [Ignore the egg-info folder under the package's new name](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/7c3be77584493f81e7a8b5a83ba2cfee45ef6a55)
- [Run the release jobs when a GitHub release is published](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/60dbc818245d3d1f0f32240af5932bcecc0700af)
- [Publish to PyPI with Trusted Publishing](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/83a9f93883dbb6cec15069f449ec3aa169a14b72)
- [Push the Docker images to the fork's GitHub registry](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/8678ee754667944c75dd84201726b2dd3d5c5153)
- [Set the version to 4.9.2.post1](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/1f881634993bee0539f127367002ce96e309e93f)

## Wav2Vec2 test (2026-10-15)

Since 4.8.4, upstream has the same fix as this fork for Wav2Vec2 and Wav2Vec2-BERT models on Intel CPUs, where MKL packs their weights, so only the fork's test remains.

- [Test Wav2Vec2 on the CPU with MKL-packed weights](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/c64a9985f2c2ff9e171ddbc847a76a8255fb7d7f)

## Docker images removed (2026-10-15)

- [Remove the Docker images and their CI job](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/d7320366142b81f2fbb043617a3570e4025b7bfe)

## CUDA 13 (2026-10-16)

The wheels are built with CUDA 13.0.3 instead of 12.8. That drops GPUs older than Turing and needs NVIDIA driver 580 or newer, and `pip install ctranslate2-reborn[cuda]` also installs cuBLAS 13. The wheels also include native code for Ada, Hopper and Blackwell GPUs; since upstream's 4.9.0 builds CUDA code with CMake's own CUDA support, the list of GPU architectures is set in the wheel build scripts.

- [Upgrade CCCL to 3.0.1 for CUDA 13 support](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/bfefe5d3b02e72eb6170f775237a96a1807fd99d)
- [Find CUDA 13 DLLs on Windows](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/7e8bc3f915f38abc729e43f2f1d5f77b3f7e5170)
- [Build the CI wheels with CUDA 13.0.3](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/725d8c8ff660b64f75f4ab572df4de0b73cee4c6)
- [Add a cuda extra that installs cuBLAS from NVIDIA's pip packages](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/0c81dc16bdb40d8b2e2ab29e14b5a17b18743af3)
- [Load cuBLAS from PyTorch's folder on Windows when the cuda extra is missing](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/d3510bea308541fd949599290d0c3e2ae03fc363)
- [Prefer PyTorch's cuBLAS on Windows over NVIDIA's pip copy](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/a6295d805d9ad9abce38b2909a66055b0026159d)

## Python 3.9 dropped (2026-10-16)

- [Drop Python 3.9](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/db789e154aae59bc38aacf6da985812cb30a2076)

## CUDA 12.8 wheels on GitHub releases (2026-10-17)

PyPI keeps the CUDA 13 wheels. Each GitHub release also gets CUDA 12.8 wheels for Linux and Windows, labeled `+cu128`, for GPUs older than Turing and NVIDIA drivers older than 580.

- [Build CUDA 12.8 wheels and attach them to GitHub releases](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/ac21000c68bc408c4a1a421848388a00ef2344a7)

## Empty batches (2026-10-18)

An empty batch no longer crashes the process on the CPU or raises misleading errors on CUDA: `Generator.forward_batch`, `Encoder.forward_batch`, Whisper's `encode` and `detect_language` and the Wav2Vec2 and Wav2Vec2-BERT encoders return empty outputs with the shape a non-empty call has.

- [Return empty outputs for empty batches instead of crashing](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/aec5a6b4142035b6e86e14f40acf19155b99ca01)
- [Test empty batches on every model type](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/8b72aa4eef36db7ff955e19373de8e771139a84f)

## BERT-family converter tests (2026-10-18)

Since 4.9.1, upstream has the same fix as this fork for converting BERT, RoBERTa, XLM-RoBERTa and CamemBERT models with Transformers 5, so only the fork's tests remain.

- [Test the BERT-family converters on tiny models](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/634651d0d4524526da4e8a8179fc3a3bba9a89ca)

## Qwen3-Embedding (2026-10-18)

Qwen3-Embedding models, and other Qwen3-based embedding models such as Yuan-embedding-2.0-en and harrier-oss-v1-0.6b, convert with `--model_type Qwen3Embedding` and run with `ctranslate2.Encoder`, whose `pooler_output` is each text's last-token embedding, unnormalized. Models that add layers to Qwen3 are refused instead of being converted without them.

- [Add Qwen3-Embedding support (decoder-as-encoder)](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/70a07fc210f9a727ada16f6bfe3bc733a9b6a1fe)
- [Return last-token pooled output for decoder-based encoders](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/76d7db362f0189c203b099b0b045495ad11ccde4)
- [Format the Qwen3-Embedding loader with black](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/6a065d3f726bd2c9d9865c9afee4686c418f0c14)
- [Skip packing the output projection when loading a decoder for an encoder](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/84cb0664f7e2a880b6dd462dbe8760e7068fddd2)
- [Return empty outputs for an empty batch in decoder-based encoders](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/fbca48b711653c753a541a00e591a54ba05cd3b4)
- [Test Qwen3-Embedding conversion of both checkpoint layouts](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/6c5b87195fee3397f2e527aa99135a70255b003a)
- [Refuse to convert Qwen3 models that add layers as Qwen3Embedding](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/3ba9c8fbab04e444087e1cb6e5b75e19bdc833d6)
- [Test an empty batch on a Qwen3-Embedding model](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/b97c8c19250f3e442a210d6d7a40561ecfbd63c6)

## Apple Metal backend (2026-11-11)

Upstream's 4.9.0 adds an experimental backend for Apple GPUs (the `mps` device). This fork's speed changes are written for CUDA and the CPU; on Metal, models run through upstream's code paths.

- [Keep upstream's code paths on Apple's Metal backend](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/57723a361a73bdb6122295a8b86fbc182cb1f3bf)

## Release gate (2026-11-11)

Upstream's 4.9.0 adds a release gate: before a release is published, CI compares the new wheels with the latest release on PyPI, on the CPU, and fails on worse accuracy or a confirmed 10% drop in speed. Here the gate compares with the last release of `ctranslate2-reborn` instead of upstream's, and runs when a GitHub release is published or the workflow is started from the Actions tab.

- [Compare the release gate with ctranslate2-reborn's last release](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/49e0cd3f1a504b62196e1a7f09709a219602fb44)

## Installing with packages that depend on `ctranslate2` (2026-12-11)

Packages such as faster-whisper depend on upstream's `ctranslate2` package, so pip installs it next to this fork and one overwrites the other's files. Importing the module now warns when both are installed, and the README says how to fix the install.

- [Warn at import when upstream's ctranslate2 is also installed](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/82b196a6d444e09a86ca4e63b942f8bba5049652)
- [Explain in the README how to install with packages that depend on ctranslate2](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/5724f2ef89759fefaf36b5bd9119bbf4ab1d89cb)

## Llama 3 RoPE scaling (2026-12-11)

Llama 3.1, 3.2 and 3.3 scale their rotary position frequencies. The converter saved the scaling type without its factor or the original context length, so the runtime applied no scaling and the output drifted from Transformers as prompts grew. Convert these models again to get the fix. Released as 4.9.2.post2.

- [Save Llama 3's RoPE scaling factor and original context length](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/1a1aacbc0a48e5b55918a8b4438363991c2dbfb1)
- [Set the version to 4.9.2.post2](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/c1bf5ad8995faeec5441e5b463dfc1be9437ef88)

## CI on the Windows runner image of 2026-12-07 (2026-12-11)

- [Unpack the OPUS-MT test model with Python instead of unzip](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/16641a4211d239234adab60868cc29c6424e6cf4)
- [Build the Llama 3 test's unscaled model from its own config](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/2841a0a3721f032b14c8eb81cb843b56f758bc6d)
