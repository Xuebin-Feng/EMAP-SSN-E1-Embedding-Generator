# EMAP-SSN-E1-Embedding-Generator

**This project builds upon Profluent-E1 under the terms of the Profluent-E1 Clickthrough License Agreement.**

This is a companion program to [EMAP-SSN](https://github.com/Xuebin-Feng/EMAP-SSN), the protein
sequence similarity network platform. It generates Profluent-E1 (E1-600m) embeddings of a protein
sequence set, in a file that EMAP-SSN uses like the embeddings it makes itself.

It has two modes:
- **NORM**: each sequence is embedded on its own;
- **RA** (retrieval-augmented): each sequence is embedded together with homologs, which are
  selected from a sequence similarity network made by EMAP-SSN.

It is not affiliated with or endorsed by Profluent Bio.

## Installation

You need Linux on x86_64, or WSL2 on Windows, and a recent NVIDIA GPU (see
[Requirements](#requirements)).

```bash
git clone https://github.com/Xuebin-Feng/EMAP-SSN-E1-Embedding-Generator.git
cd EMAP-SSN-E1-Embedding-Generator
./start.sh
```

The first run creates `.venv` in this folder with [uv](https://docs.astral.sh/uv/) and installs
the pinned packages: about 4 GB of downloads. If uv is missing, it is installed into
`~/.local/bin`; your shell start-up files are not changed. `start.sh` then opens a shell in this
folder with the environment active. Later runs only check the environment, which takes about a
second, and open the shell.

| Command | What it does |
| --- | --- |
| `./start.sh` | Checks `.venv`, builds or repairs it if needed, then opens a shell in it, in this folder. |
| `./start.sh <command> ...` | The same, but runs the command in the environment instead of opening a shell. The command runs in the folder you called `start.sh` from, so relative paths in it are relative to that folder. |
| `./start.sh --check-only` | Only reports: exit 0 if ready, 10 if setup is needed. With `--import`, it also imports torch, flash-attn and E1, which uses the GPU. |
| `./start.sh --setup-only` | Builds or repairs `.venv`, then exits. |

## Use with EMAP-SSN

1. Put the sequences in EMAP-SSN's `Input_Files/Sequence_Sets/`, for example `MySet.fasta`.
2. For RA mode, make a network of that set in EMAP-SSN first (Generate Embeddings, then Align
   Similarity Matrix). With the ESM C 6B model this gives
   `Input_Files/Networks_EValues/MySet_[esmc_6b]_network.h5`. NORM mode needs no network.
3. In the shell that `./start.sh` opens, generate the E1 embeddings into EMAP-SSN's `Embeddings/`
   folder:

   ```bash
   python Generate_Embeddings_E1_fast.py --data-dir ~/EMAP-SSN/Input_Files --sequence-set MySet \
       --mode RA --network-model esmc_6b --out ~/EMAP-SSN/Embeddings/'MySet_[E1_RA]_embeddings.h5'
   ```

4. Select that file in EMAP-SSN's tools, like any other embedding file.

EMAP-SSN takes the set and model names from the file name, so keep the form
`<set>_[E1_<mode>]_embeddings.h5`. It is also the default name when you leave out `--out`.

**An existing output file is resumed.** If the homologs selected for a sequence have changed, for
example with other homolog options, its embedding in that file is replaced. To keep both
versions, give the new file another name.

## Options

```bash
python Generate_Embeddings_E1_fast.py --help    # all options and their defaults
```

**Where the files are.** Without `--fasta`, `--network` and `--out`, which name single files, the
driver uses these paths in a data folder:
- `<data dir>/Sequence_Sets/<set>.fasta`;
- `<data dir>/Networks_EValues/<set>_[<network model>]_network.h5` (RA mode);
- `<data dir>/Embeddings/<set>_[E1_<mode>]_embeddings.h5`, the output.

The data folder is `--data-dir`, else the `E1_DATA_DIR` environment variable, else the current
folder.

**Other options** default to the `CONFIGURATION` block at the top of the driver:
- input: `--sequence-set`, `--network-model`;
- generation: `--mode`, `--precision`, `--bf16-speedups`;
- homolog selection: `--max-homologs`, `--top-k`, `--stride`, …

## Requirements

- **Operating system: Linux on x86_64, or WSL2 on Windows.** Tested on WSL2 (Ubuntu) on
  Windows 11. `start.sh` is a bash script and the pinned packages are Linux x86_64 CUDA
  builds, so it does not install on macOS or on Windows outside WSL2. ARM Linux is untested.
- **GPU: an NVIDIA GPU of the Ampere generation or newer** (compute capability 8.0 or higher,
  for example RTX 30 and 40 series, A100, L40, H100), with a driver for CUDA 12.8.
  flash-attn 2 supports no older GPUs.
  - Tested on an RTX 4070 (12 GB); a full RA run used at most 3.8 GiB of GPU memory.
  - **`--device cpu` fails on a machine with an NVIDIA GPU** (the Triton RMSNorm kernel gets
    CPU tensors).
  - **Without an NVIDIA GPU,** setup and `./start.sh --check-only --import` succeed, but the
    first embedding fails in flash-attn. With `USE_FLASH_ATTN=0`, NORM mode runs on the CPU, at
    about 2.5 s per sequence of about 300 residues on 4 threads, with results that are not
    bit-for-bit those of the GPU. RA mode does not run on the CPU in practice: the first query
    needed more than 14 GB of RAM.
- **Memory and disk,** for an RA run of 12,927 sequences: 5.3 GiB of RAM, and about 10 GB for the
  embeddings. `.venv` takes about 8 GB, and the E1 weights 1.2 GB (in the Hugging Face cache).
- **Network:** PyPI, GitHub (the prebuilt flash-attn wheel) and Hugging Face (the E1 weights,
  fetched on first use; no login needed).

## Speed and reproducibility

- **The embeddings are bit for bit those of the unmodified E1 code,** computed in fewer GPU steps.
  On an RTX 4070, NORM mode is 1.9× faster than with the unmodified code, and an RA run of 12,927
  sequences takes about 2 hours (0.55 s per sequence).
- **Runs are reproducible.** `setup/requirements.txt` and `setup/constraints.txt` pin every
  package, and bit-for-bit results depend on those versions. E1's RMSNorm is a Triton kernel that
  otherwise picks its warp count by timing it in each process, which can change results slightly;
  the driver fixes it at 4 (`E1_RMSNORM_NUM_WARPS`; an empty string lets the kernel choose).
- **The RMSNorm kernel is bundled,** unmodified. Upstream E1 downloads it from the Hugging Face
  Hub on every run without fixing a version, and silently changes to PyTorch's RMSNorm when it is
  missing, which changes the embeddings slightly.
- **Faster, not bit for bit (opt-in).** `--bf16-speedups` is about 5 % faster, and results differ
  at bf16 rounding level (per-residue cosine ≥ 0.9997).

`third_party/E1/MODIFICATIONS.md` lists the changes to E1, and `benchmarks/README.md` has the
measurements and the scripts that made them.

## Layout

| Path | Contents |
| --- | --- |
| `start.sh`, `setup/` | Environment setup and readiness check (`setup/check_env.py`), pinned versions |
| `Generate_Embeddings_E1_fast.py` | The driver to use, with `third_party/E1` (override with `E1_SOURCE_DIR`) |
| `Generate_Embeddings_E1.py` | The original driver, before the speed-ups, kept for comparison |
| `third_party/E1/` | Profluent-E1 at `bfd2620` with this project's changes, listed in `MODIFICATIONS.md` |
| `benchmarks/` | Profiling, equivalence and timing scripts |
| `CHANGELOG.md`, `CITATION.cff` | Release history, citation metadata |

## Profluent-E1

- Code: <https://github.com/Profluent-AI/E1> (Profluent Bio Inc.), commit
  `bfd2620a602248499f3d2583d85a7ecddf0b6e02`.
- Model weights: <https://huggingface.co/Profluent-Bio/E1-600m>. They are not included, and
  are downloaded on first use.
- Paper: Profluent E1, bioRxiv, <https://doi.org/10.1101/2025.11.12.688125>
- Licences:
  - Profluent-E1 is under the Profluent-E1 Clickthrough License Agreement and its Attribution
    Guidelines. The model code on its own is under the Apache License 2.0 (Agreement § 4).
  - `third_party/E1` keeps upstream's `LICENSE`, `NOTICE`, `ATTRIBUTION` and `README.md`.
  - Every file changed from upstream starts with a notice, and `third_party/E1/MODIFICATIONS.md`
    lists the changes (Agreement § 5).
  - `src/E1/model/flash_attention_utils.py` is adapted from
    [flash-attention](https://github.com/Dao-AILab/flash-attention) (BSD-3-Clause); its header
    is kept.
  - The bundled kernel `src/E1/model/triton_layer_norm/` is also from flash-attention
    (BSD-3-Clause), with its `LICENSE`, `AUTHORS` and `PROVENANCE.md`.
- In this repository's history, the commit "Import Profluent-E1 at bfd2620, unmodified" is the
  untouched upstream copy, so `git diff` against it shows every change. (The source archives of
  a release have no history; clone the repository for this.)

## Citing

Please cite the release you used, with the metadata in [CITATION.cff](CITATION.cff) (GitHub's
"Cite this repository" button), and the Profluent-E1 paper: Jain, S.; Beazer, J.; Ruffolo, J. A.;
Bhatnagar, A.; Madani, A. *E1: Retrieval-Augmented Protein Encoder Models*. bioRxiv (2025).
<https://doi.org/10.1101/2025.11.12.688125>

## Licence

- The files outside `third_party/` are licensed under the Apache License 2.0 (`LICENSE`).
  Copyright 2026 Xuebin Feng, University of Toronto; see `NOTICE`.
- `third_party/E1` stays under Profluent-E1's own terms (above).
