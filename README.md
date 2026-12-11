# CTranslate2-Reborn

An unofficial fork of CTranslate2.

Each release has the version number of the upstream release it's based on, followed by `.post1`, `.post2`, `.post3` and so on: for example, `4.8.3.post1`.

[Differences from upstream](https://github.com/BBC-Esq/CTranslate2-Reborn/blob/master/DIFFERENCES_FROM_UPSTREAM.md) lists every change this fork makes, oldest first.

## Installation

```bash
pip install ctranslate2-reborn
```

> Can't be installed alongside upstream's `ctranslate2` package, since both install the `ctranslate2` module. Uninstall `ctranslate2` and use `ctranslate2-reborn` instead.

Packages that depend on `ctranslate2`, such as faster-whisper, install upstream's package again, and `import ctranslate2` may then load it instead of this fork. After installing such a package, run:

```bash
pip uninstall -y ctranslate2
pip install --force-reinstall --no-deps ctranslate2-reborn
```

For NVIDIA GPUs, use `pip install ctranslate2-reborn[cuda]`, which also installs cuBLAS. If PyTorch for CUDA 13 is already installed, the plain install is enough.

> CUDA 13 needs a Turing or newer GPU (GTX 16-series, RTX 20-series and up) and NVIDIA driver 580 or newer. For older GPUs or drivers, each [release](https://github.com/BBC-Esq/CTranslate2-Reborn/releases) also has CUDA 12.8 wheels.

## License

MIT; see [LICENSE](https://github.com/BBC-Esq/CTranslate2-Reborn/blob/master/LICENSE). CTranslate2-Reborn is based on CTranslate2 by SYSTRAN and The OpenNMT Authors.
