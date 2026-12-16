# Changelog

All notable changes to EMAP-SSN-E1-Embedding-Generator are documented in this file. The project
uses [Semantic Versioning](https://semver.org/); command-line options, file names and file
formats may still change before version 1.0.0.

## [0.1.0] - 2026-12-16

First release: a companion program to [EMAP-SSN](https://github.com/Xuebin-Feng/EMAP-SSN) that
generates Profluent-E1 embeddings for it. This project builds upon Profluent-E1 under the terms of
the Profluent-E1 Clickthrough License Agreement.

### Added

- **`Generate_Embeddings_E1_fast.py`**, the driver to use. It writes per-residue Profluent-E1
  (E1-600m) embeddings of a FASTA file to `<set>_[E1_<mode>]_embeddings.h5`, the file name and
  format EMAP-SSN reads.
  - Single-sequence (NORM) mode, and retrieval-augmented (RA) mode with homologs selected from
    an EMAP-SSN network.
  - Command-line options for every setting; an unfinished output file is resumed.
  - Data outside the repository: `--data-dir`, `E1_DATA_DIR`, or single files with `--fasta`,
    `--network` and `--out`.
- **`third_party/E1`**: Profluent-E1 at `bfd2620` with speed-ups. By default its results are
  bit-for-bit those of the unmodified code; `E1_BF16_SPEEDUPS=1` or `--bf16-speedups` turns on
  faster changes that differ at bf16 rounding level. `MODIFICATIONS.md` lists every change.
- **The Triton RMSNorm kernel E1 uses**, bundled unmodified in place of a download from the
  Hugging Face Hub on every run, with its warp count fixed at 4 so that runs are reproducible.
- **`start.sh`**: builds, checks and opens a pinned Python 3.12 environment with uv.
- **`Generate_Embeddings_E1.py`**: the original driver, before the speed-ups, kept for
  comparison.
- **`benchmarks/`**: the profiling, equivalence and timing scripts behind the numbers in the
  README.

### Known limitations

- Linux x86_64 (or WSL2) with an NVIDIA GPU of the Ampere generation or newer is required.
  Tested on one GPU, an RTX 4070; bit-for-bit results have not been checked on others.
- `--device cpu` fails on a machine with an NVIDIA GPU.

[0.1.0]: https://github.com/Xuebin-Feng/EMAP-SSN-E1-Embedding-Generator/releases/tag/v0.1.0
