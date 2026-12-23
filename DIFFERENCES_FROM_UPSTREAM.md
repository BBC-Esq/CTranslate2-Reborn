# Differences from upstream

CTranslate2-Reborn is upstream CTranslate2 4.9.4 plus the changes below, oldest first. Each one links to its commit.

## Speed (2026-10-14)

On an RTX 4090 under Windows, these make Whisper large-v3 about 2.3 times as fast, and Qwen3 and Gemma 3 text generation 2 to 4 times as fast at batch size 1. Most of the gain comes from the first change, which matters most on Windows (Linux hasn't been measured). Results don't change beyond floating-point rounding.

- [Skip cudaSetDevice in the CUDA allocators when the device is already current](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/11f5c240093f2ec233f9e1a2b2785491a2fa6647)
- [Normalize short rows with one warp per row in the CUDA RMSNorm](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/16dc2398040eaa9a46e5365e87a01d60c7b00dbf)
- [Compute softmax with one warp per row for rows of up to 1024 values on CUDA](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/c352b21d8ab8a4b2f83792e3f6cf965cd718aeea)
- [Rotate attention heads with one warp per row and vector loads on CUDA](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/e991338cb5e098b436227e214a0db506bbdaad3d)
- [Attend with grouped-query keys and values without repeating their heads](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/e144a0b98c519a00ef867db8c3c4820fd0a7f92d)
- [Keep the padding on the GPU when it is under 5% of the batch](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/6bba323dd50ad0715608416cccb17f400d610b13)
- [Split the fused QKV projection directly into heads](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/d739f158e3e981bd02e88c1f7a75d414dcf16dd0)
- [Normalize and rotate query and key heads in one pass on CUDA](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/68dc0701cb4f3d03d3aca858147e639496f2023b)
- [Apply the gated activation of feed-forward networks in one pass](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/58e8b7bbbbe0e666f6086434470d9b0ee99837a5)
- [Compute softmax with one block per row for rows of up to 8192 values on CUDA](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/1e0ba272f15df9e26cb3e6da27f889eade92f383)
- [Concatenate along inner axes with one kernel on CUDA](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/893877c4626e2e5535d5ae6b81761151014f4308)

## Gemma 3 fix (2026-10-15)

- [Fix Gemma 3 sliding window attention](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/465acfafc61d1abfbb7be52ecc8d7ff09bde3ea0)

Prompts longer than the sliding window no longer give degenerate output that varies from run to run. Since 4.9.1, upstream's converter has the same fix as this fork's had for the RoPE and score scaling of Gemma 3 4B, 12B and 27B, so only the sliding window fix remains; models converted with an older upstream converter need to be converted again.

## Packaging (2026-10-15)

- [Run the CI workflow only when started from the Actions tab](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/541e271fc993c0684064994fd0536489062dfeb9)
- [Publish the Python package as ctranslate2-reborn](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/78827bfe49d28bf0151791efc1fddb69b38f6dcd)
- [Add Blair Chintella to the copyright notice](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/be8c8982b6dcf053ab0c82991ba01c4346abb29c)

## Documentation (2026-10-15)

- [Replace the README with a short description of the fork](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/e15b0648c689b5adde27bd521fe52c3051adba3f)
- [Remove upstream's contributing guide, release checklist and security policy](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/8d630551b66742ffdad5875f2c554146e3e20a38)
- [Remove upstream's documentation website, examples and tools](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/6847f0565e0612e42bc3420247087f82ab02fa31)

## Release pipeline (2026-10-15)

- [Read only the X.Y.Z part of the version in CMake](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/98939685e31aa7def3f361918591ff26b10ee468)
- [Ignore the egg-info folder under the package's new name](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/a3ce17a66402d37449ce57f41a3daf6ff858e1c1)
- [Run the release jobs when a GitHub release is published](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/cbecf266e10f6cc05d912828ae19aedbbf080c09)
- [Publish to PyPI with Trusted Publishing](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/679c215e4b335d5ec052117148a4189331489b50)
- [Push the Docker images to the fork's GitHub registry](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/3758f3d3d63de2287cca9369adaee4bc149a593c)
- [Set the version to 4.9.4.post1](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/53340dd8db8a989b47959f671c16ba42b56c0825)

## Wav2Vec2 test (2026-10-15)

Since 4.8.4, upstream has the same fix as this fork for Wav2Vec2 and Wav2Vec2-BERT models on Intel CPUs, where MKL packs their weights, so only the fork's test remains.

- [Test Wav2Vec2 on the CPU with MKL-packed weights](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/ea833f3b25b89cba966d3cca7eb7a7394cbe78be)

## Docker images removed (2026-10-15)

- [Remove the Docker images and their CI job](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/f670088e4182b3f7fdd7f017d202a2124e60ff5f)

## CUDA 13 (2026-10-16)

The wheels are built with CUDA 13.0.3 instead of 12.8. That drops GPUs older than Turing and needs NVIDIA driver 580 or newer, and `pip install ctranslate2-reborn[cuda]` also installs cuBLAS 13. The wheels also include native code for Ada, Hopper and Blackwell GPUs; since upstream's 4.9.0 builds CUDA code with CMake's own CUDA support, the list of GPU architectures is set in the wheel build scripts.

- [Upgrade CCCL to 3.0.1 for CUDA 13 support](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/afc663eec97fd4af39f78f2e8939d82a89ee7b09)
- [Find CUDA 13 DLLs on Windows](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/edfa92a114b49acb44b848c82eb1744e779f33f7)
- [Build the CI wheels with CUDA 13.0.3](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/c6132ad431a327f4ed4cff16a56af463d61c1ae6)
- [Add a cuda extra that installs cuBLAS from NVIDIA's pip packages](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/98f3e0150b3253091c935d6503fa0c161af1ccce)
- [Load cuBLAS from PyTorch's folder on Windows when the cuda extra is missing](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/663f3bad33d2b1d76c668b088380119d00ca727a)
- [Prefer PyTorch's cuBLAS on Windows over NVIDIA's pip copy](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/54290303e0db493207bb402289edb9566fe8bd94)

## Python 3.9 dropped (2026-10-16)

- [Drop Python 3.9](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/b47a5836ddc3deb6f88a670baa60744957ca2c82)

## CUDA 12.8 wheels on GitHub releases (2026-10-17)

PyPI keeps the CUDA 13 wheels. Each GitHub release also gets CUDA 12.8 wheels for Linux and Windows, labeled `+cu128`, for GPUs older than Turing and NVIDIA drivers older than 580.

- [Build CUDA 12.8 wheels and attach them to GitHub releases](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/942f7190db586313c75c19a4f4e152a5f22e2487)

## Empty batches (2026-10-18)

An empty batch no longer crashes the process on the CPU or raises misleading errors on CUDA: `Generator.forward_batch`, `Encoder.forward_batch`, Whisper's `encode` and `detect_language` and the Wav2Vec2 and Wav2Vec2-BERT encoders return empty outputs with the shape a non-empty call has.

- [Return empty outputs for empty batches instead of crashing](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/02a5e91ed73efb59b9307928b7db68e4f29d04f9)
- [Test empty batches on every model type](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/f240cca464b2bd68a3180210d3c6a7b8b0b4eee4)

## BERT-family converter tests (2026-10-18)

Since 4.9.1, upstream has the same fix as this fork for converting BERT, RoBERTa, XLM-RoBERTa and CamemBERT models with Transformers 5, so only the fork's tests remain.

- [Test the BERT-family converters on tiny models](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/2d41eb338b9a7e765a036844641bdcb4ccc9b2c6)

## Qwen3-Embedding (2026-10-18)

Qwen3-Embedding models, and other Qwen3-based embedding models such as Yuan-embedding-2.0-en and harrier-oss-v1-0.6b, convert with `--model_type Qwen3Embedding` and run with `ctranslate2.Encoder`, whose `pooler_output` is each text's last-token embedding, unnormalized. Models that add layers to Qwen3 are refused instead of being converted without them.

- [Add Qwen3-Embedding support (decoder-as-encoder)](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/ced48664b1d00e4a4171c195934aa1661f2d472b)
- [Return last-token pooled output for decoder-based encoders](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/bc10f417eb73740be8a53945b2d966118d54746f)
- [Format the Qwen3-Embedding loader with black](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/f2bfad25ea01a9b8073074a73bf479b43706bcce)
- [Skip packing the output projection when loading a decoder for an encoder](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/628038f3d9b9950dd67e712c7186220173b4635a)
- [Return empty outputs for an empty batch in decoder-based encoders](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/264c648ec217161f0c01d201f9f45529a7ad6cb2)
- [Test Qwen3-Embedding conversion of both checkpoint layouts](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/2e988fe7c2d66c06327144a30e04ba874f297dc9)
- [Refuse to convert Qwen3 models that add layers as Qwen3Embedding](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/f36036927f558f5faf3dd46d66138cf6448d8c1a)
- [Test an empty batch on a Qwen3-Embedding model](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/70067942a26d300d0c71190a36814ce13dfefb03)

## Apple Metal backend (2026-11-11)

Upstream's 4.9.0 adds an experimental backend for Apple GPUs (the `mps` device). This fork's speed changes are written for CUDA and the CPU; on Metal, models run through upstream's code paths.

- [Keep upstream's code paths on Apple's Metal backend](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/4aaf293c701f4c59564734731254f771bcd9aa94)

## Release gate (2026-11-11)

Upstream's 4.9.0 adds a release gate: before a release is published, CI compares the new wheels with the latest release on PyPI, on the CPU, and fails on worse accuracy or a confirmed 10% drop in speed. Here the gate compares with the last release of `ctranslate2-reborn` instead of upstream's, and runs when a GitHub release is published or the workflow is started from the Actions tab.

- [Compare the release gate with ctranslate2-reborn's last release](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/1de8a276f426baefd949a8a80b4d96b33c408857)

## Installing with packages that depend on `ctranslate2` (2026-12-11)

Packages such as faster-whisper depend on upstream's `ctranslate2` package, so pip installs it next to this fork and one overwrites the other's files. Importing the module now warns when both are installed, and the README says how to fix the install.

- [Warn at import when upstream's ctranslate2 is also installed](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/2895617644d517403fc55c2b19b439495b6b4900)
- [Explain in the README how to install with packages that depend on ctranslate2](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/b93e556ebb9b695e5178b972bec2767d0ac6a8b1)

## Softmax and Gemma attention windows on upstream 4.9.4 (2026-12-22)

Upstream's 4.9.4 fixes a 32-bit overflow in its softmax kernel for very large batches; the first change applies the same fix to this fork's two faster softmax kernels. Upstream's 4.9.4 also converts Gemma models with a window on each sliding layer and applies it by masking the scores of the whole prompt, which takes memory that grows with the square of the prompt length. With the second change, such models run through this fork's sliding window code instead (same results, measured against Hugging Face; on Gemma 3 4B with a 16,000-token prompt, about half the time and 7 GB less GPU memory). Converted models are the same as upstream's and run on both.

- [Compute row offsets in 64 bits in the softmax kernels for rows of up to 8192 values](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/8f33846d11adc9506caecd6c44c97facc1db0295)
- [Apply absolute attention windows of decoder layers with a trimmed cache](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/20a8c6d2f79fb4ab3bde3db2bba2ca12c7ae7691)

## Upstream fixes ahead of upstream's next release (2026-12-22)

Two fixes from upstream's development branch that are not in an upstream release yet: Gemma 4 conversion with Transformers 5.15 or newer, and a cap on the GPU memory that Conv1D uses for long inputs. They leave this list when upstream releases them.

- [Fix Gemma 4 conversion on heterogeneous configs in Transformers >= 5.15 (#2252)](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/8f2b847ae510aac2b436c2e19e9f94eb089ef652)
- [Bound GPU Conv1D im2col workspace and use 64-bit offsets (#2257)](https://github.com/BBC-Esq/CTranslate2-Reborn/commit/a465ef51ae4b43b506d4cc7c5e2b8ab74fdcc536)
