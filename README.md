<p align="center">
  <img src="images/logo.png" alt="tRNAZAP" width="300"/></br>
  tRNA ionic current model and alignment tools</br></br>
  <img src="images/graphic_abstract.png" />
</p>


## Table of Contents

- [Installation](#installation)
- [Overview](#overview)
- [Available models](#available-models)
- [1. Inference](#1-inference)
  - [1.1 Running inference](#11-running-inference)
    - [Python API](#python-api)
    - [CLI — `infer` and `infer-multi`](#cli--infer-and-infer-multi)
    - [Length-grouped batching](#length-grouped-batching)
  - [1.2 Working with results](#12-working-with-results)
    - [In memory — `InferenceResults`](#in-memory--inferenceresults)
    - [On disk — `ZIRReader`](#on-disk--zirreader)
    - [The read object — `ReadResultDetailed` vs `ReadResult`](#the-read-object--readresultdetailed-vs-readresult)
    - [Variable region](#variable-region)
  - [1.3 Inference visualization](#13-inference-visualization)
- [2. Alignment](#2-alignment)
  - [2.1 `trnazap align`](#21-trnazap-align)
  - [2.2 `trnazap alignment_visualize`](#22-trnazap-alignment_visualize)
- [End-to-end example](#end-to-end-example)

# Installation

```bash
git clone https://github.com/genometechlab/tRNAZAP.git
cd tRNAZAP
pip install -e .
```

> ⚠️ The `trnazap align` and `trnazap alignment_visualize` commands require
> [`samtools`](https://www.htslib.org) on your `PATH`.

# Overview

`trnazap` classifies and segments nanopore ionic-current signals into
biologically relevant regions (variable region, ONT adapter, 3′ and 5′ splint),
and aligns the resulting reads against reference tRNA databases.

The package exposes two interfaces that share the same underlying code:

1. A **command-line interface** (`trnazap <command>`) — the recommended entry
   point, used by the scripts in [`example/`](./example).
2. A **Python API** (`from trnazap import ...`) for notebook / programmatic use.

A typical workflow is: **infer** (POD5 → `.zir` inference archive) → **align**
(`.zir` + basecalled BAM → aligned BAM) → **visualize** the alignment.

# Available models

Every model's config (`.yaml`) and weights (`.pth`) are included in this
repository, under [`configs/`](./configs) and [`checkpoints/`](./checkpoints):

```
tRNA_zap/
├── configs/
│   └── <model_config>.yaml
├── checkpoints/
│   └── <model_weights>.pth
└── ...
```

| Model / config                                                                             | Substrate            | Weights                                                                |
|--------------------------------------------------------------------------------------------|----------------------|------------------------------------------------------------------------|
| [`zap_s54_c79_BIOyeast_fragmented.yaml`](./configs/zap_s54_c79_BIOyeast_fragmented.yaml)   | Yeast (biological)   | [`.pth`](./checkpoints/zap_s54_c79_BIOyeast_fragmented.pth)            |
| [`zap_s54_c79_IVTyeast_fragmented.yaml`](./configs/zap_s54_c79_IVTyeast_fragmented.yaml)   | Yeast (IVT)          | [`.pth`](./checkpoints/zap_s54_c79_IVTyeast_fragmented.pth)            |
| [`zap_s54_c51_BIOecoli_fragmented.yaml`](./configs/zap_s54_c51_BIOecoli_fragmented.yaml)   | E. coli (biological) | [`.pth`](./checkpoints/zap_s54_c51_BIOecoli_fragmented.pth)            |
| [`zap_s54_c51_IVTecoli_fragmented.yaml`](./configs/zap_s54_c51_IVTecoli_fragmented.yaml)   | E. coli (IVT)        | [`.pth`](./checkpoints/zap_s54_c51_IVTecoli_fragmented.pth)            |
| [`zap_s36_c79_UNIyeast.yaml`](./configs/zap_s36_c79_UNIyeast.yaml) ⚠️ _experimental_       | Yeast (biological + IVT) | [`.pth`](./checkpoints/zap_s36_c79_UNIyeast.pth)                       |
| [`zap_s36_c51_UNIecoli.yaml`](./configs/zap_s36_c51_UNIecoli.yaml) ⚠️ _experimental_       | E. coli (biological + IVT) | [`.pth`](./checkpoints/zap_s36_c51_UNIecoli.pth)                       |

> ⚠️ The `UNI` (unified) models are **experimental**. Each one is a single
> model that handles both biological and IVT samples for its organism, instead
> of the separate `BIO` and `IVT` models above.

> 💡 The path to the weights is set inside the YAML config (`checkpoint_path`)
> and is resolved relative to the config file. If you move the weights or copy
> a config elsewhere, update that path accordingly.

# 1. Inference

Inference classifies each read and segments it into its regions
(variable region, ONT adapter, 3′/5′ splint). Running it involves three
independent choices:

1. **How you run it** — the [Python API](#python-api) or the
   [CLI](#cli--infer-and-infer-multi).
2. **Where results go** — held [in memory](#in-memory--inferenceresults)
   (Python API only) and/or written to a `.zir` archive
   [on disk](#on-disk--zirreader) (both interfaces).
3. **How much detail per read** — the full
   [`ReadResultDetailed`](#the-read-object--readresultdetailed-vs-readresult)
   or the lightweight `ReadResult`, selected with a single `save_raw` flag.

Whichever combination you pick, the storage containers (`InferenceResults`,
`ZIRReader`) share one access interface, and the per-read objects
(`ReadResultDetailed`, `ReadResult`) share another — so downstream code is the
same regardless of how inference was run. Those shared types are documented once
in [§1.2](#12-working-with-results).

## 1.1 Running inference

### Python API

```python
from trnazap import Inference

# POD5 input: a single file, a directory, or a list of either
pod5_pth = ["Path/to/pod5/dir1", "Path/to/file.pod5"]

# device: "cuda" for GPU, "cpu" for a few reads, or None to auto-select CUDA.
# save_raw=True keeps full ReadResultDetailed reads; the default compresses to ReadResult.
infer_engine = Inference(
    "configs/zap_s54_c79_BIOyeast_fragmented.yaml",
    device="cuda",
    save_raw=False,
    # length_buckets=None,        # turn off length-grouped batching (on by default)
    # bucket_batch_scaling=0.0,   # experimental, see "Length-grouped batching"
    # num_workers=4,              # processes preparing reads while the model runs
    # region_method="max_sum",    # how the variable region is located, see "Variable region"
)

results = infer_engine.predict(
    pod5_paths=pod5_pth,
    read_ids=None,     # None = all reads in the POD5(s); or pass a list of read-id strings
    batch_size=32,     # reads per batch
    output_path=None,  # set to a .zir path to also write results to disk
    return_results=True,
)
```

`predict(...)` can deliver its output **in RAM**, **on disk**, or **both** —
controlled by `return_results` and `output_path`:

| `return_results` | `output_path` | Result |
|------------------|---------------|--------|
| `True` (default) | `None` | Returns an `InferenceResults` held in memory. Best for notebooks / small runs. |
| `False` | `"run.zir"` | Streams straight to a `.zir` on disk, returns `None`. Memory-efficient for large datasets. |
| `True` | `"run.zir"` | Does both: returns `InferenceResults` **and** writes the `.zir`. |

> ⚠️ `return_results=False` with `output_path=None` does nothing and raises a
> `ValueError`.

### CLI — `infer` and `infer-multi`

The CLI always writes results to a `.zir` archive on disk (there is no in-memory
mode); load them back later with a [`ZIRReader`](#on-disk--zirreader), or feed
them straight into [`trnazap align`](#21-trnazap-align).

#### `trnazap infer` (single device)

```bash
trnazap infer \
  --input   ./data/yeast/yeast.pod5 \
  --config  ./configs/zap_s54_c79_BIOyeast_fragmented.yaml \
  --output  ./data/yeast/yeast_zap_inference.zir \
  --batch-size 1024
```

| Flag | Description |
|------|-------------|
| `--input`, `-i` | POD5 file, several POD5 files, or a directory of POD5s (**required**) |
| `--config`, `-c` | Model config YAML (**required**) |
| `--output`, `-o` | Output `.zir` file (or directory, if sharding) |
| `--batch-size` | Reads per inference batch (default: `32`) |
| `--shard-size` | Reads per output shard when writing `.zir` (default: single file) |
| `--save-raw` | Keep full `ReadResultDetailed` reads (default: compress to `ReadResult`) |
| `--no-progress` | Disable progress bars |
| `--force-cpu` | Force CPU-only inference (default: use CUDA if available) |
| `--length-buckets` | Length groups for batching, as token counts (`128,192,...`), or `none` to turn grouping off (default: see [below](#length-grouped-batching)) |
| `--bucket-batch-scaling` | ⚠️ _Experimental._ Larger batches for shorter reads; `0` = off (default). See [below](#length-grouped-batching) |
| `--num-workers` | Processes that read and prepare reads while the model runs (default: `4`; `0` = no extra processes, slower, for debugging). See [below](#length-grouped-batching) |
| `--region-method` | How each read's variable region is located: `max_sum` (default), `viterbi` or `first_last`. See [Variable region](#variable-region) |

#### `trnazap infer-multi` (multi-GPU)

For large datasets on a multi-GPU machine. It collects all read IDs, splits them
into shards, and runs one worker per GPU. Each worker writes its own
`results_<shard_idx>.zir` into the results directory.

```bash
trnazap infer-multi \
  --input       ./data/big_run/ \
  --config      ./configs/zap_s54_c79_BIOyeast_fragmented.yaml \
  --results-dir ./data/big_run/zap_inference/ \
  --shard-size  500000 \
  --batch-size  1024
```

| Flag | Description |
|------|-------------|
| `--input`, `-i` | POD5 file or directory of POD5s (**required**) |
| `--config`, `-c` | Model config YAML (**required**) |
| `--results-dir`, `-o` | Directory for the output shard `.zir` files (default: current dir) |
| `--shard-size` | Reads per shard handed to a GPU worker (default: `1000000`) |
| `--batch-size` | Reads per batch, per worker (default: `1024`) |
| `--gpus` | Number of GPUs to use (default: all detected via `torch.cuda.device_count()`) |
| `--save-raw` | Keep full `ReadResultDetailed` reads (default: compress to `ReadResult`) |
| `--no-progress` | Disable per-worker progress bars |
| `--length-buckets` | Same as for `infer` |
| `--bucket-batch-scaling` | Same as for `infer` (⚠️ _experimental_) |
| `--num-workers` | Same as for `infer`, **per GPU** (4 GPUs × 4 workers = 16 processes) |
| `--region-method` | Same as for `infer` |

> 💡 The result is several `.zir` shards. Feed them all to `trnazap align` at
> once (`--inference shard0.zir shard1.zir ...`), or open them together with a
> single `ZIRReader([...])`.

<a id="length-grouped-batching"></a>
<details>
<summary><b>Length-grouped batching</b> (on by default): how reads are batched, memory use, and the batching options</summary>

Reads in a batch are padded to the length of the longest one, and padding is
wasted GPU work. To keep it small, inference groups reads of similar length
and builds each batch from a single group, so short reads are no longer padded
to match an occasional long one. This is **on by default** and **does not
change the results** (up to floating-point rounding), only how fast they arrive.

Read length is measured in *tokens*: signal samples divided by the model's
`chunk_size` (54 or 36), capped at the model's `max_seq_len` (1200). The default
groups are, in tokens:

```
<96 · 96–111 · 112–127 · … (steps of 16) … · 240–255 ·
256–287 · 288–319 · 320–351 · 352–383 · 384–447 · 448–511 ·
512–639 · 640–767 · 768–1023 · ≥1024
```

i.e. the boundaries `96, 112, 128, 144, 160, 176, 192, 208, 224, 240, 256, 288,
320, 352, 384, 448, 512, 640, 768, 1024` (21 groups). They are fine where most
tRNA reads fall and coarse in the rare long tail, and were picked from the
read-length distributions of E. coli, yeast and human data for both model
strides.
In simulation they cut the padding from 50–80% of every batch to about 5%.

**What changes for you**

- **Output order.** Reads come out group by group, not in POD5 order. Results
  are looked up by read ID everywhere, so nothing downstream depends on the
  order. With `--shard-size`, each shard holds the reads that were done
  together.
- **Memory.** Reads are prepared by several processes at once
  (`--num-workers`, default 4), and each one groups its own share of the reads.
  A group's reads wait in memory until there are `--batch-size` of them;
  whatever is left at the end of the input is processed as smaller batches. So
  up to about *workers × groups × batch size* reads can be waiting. Per worker,
  with the 21 default groups and `--batch-size 1024`, that is about 21,500
  reads: typically under 1 GB of signal, and at most about 1.7 GB if every group
  fills up with reads at its upper length (`chunk_size` 54; less for 36). With
  the default 4 workers, multiply by 4 (typically a few GB, at most about
  7 GB). Lower `--num-workers` or `--batch-size` if RAM is tight.
- **Custom groups.** `--length-buckets 128,192,256,384` sets your own
  boundaries; `--length-buckets none` turns grouping off and batches reads in
  POD5 order, as before. In Python, pass `length_buckets=[128, 192, 256, 384]`
  or `length_buckets=None` (and `bucket_batch_scaling=...`) when creating the
  `Inference` engine.

**Larger batches for short reads — `--bucket-batch-scaling` (⚠️ experimental)**

With grouping alone, every batch has `--batch-size` reads, so a batch of short
reads uses much less GPU memory than a batch of long ones. `--batch-size` has
to be chosen for the long ones, and the GPU is under-used on everything else.
`--bucket-batch-scaling M` gives shorter groups proportionally larger batches:

- `0` — off (default): every group uses `--batch-size`.
- `1` — every full batch holds about as many tokens as a full batch of the
  longest reads, so all batches cost about the same.
- between `0` and `1` — part of the way there; a more cautious setting.
- above `1` — short-read batches get *bigger* than a full batch of long reads;
  allowed, but a warning is logged and it can run out of GPU memory.

The longest group always uses exactly `--batch-size`, so if that batch size
fits your GPU today, any value up to `1` fits too. For example, with
`--batch-size 1024` and `max_seq_len` 1200:

| Group (tokens) | `M = 0` | `M = 0.5` | `M = 1` |
|---|---|---|---|
| `<96` | 1024 | 6912 | 12800 |
| `240–255` | 1024 | 2912 | 4800 |
| `≥1024` | 1024 | 1024 | 1024 |

The actual batch size per group is logged when the run starts.

> ⚠️ Larger batches also mean more reads waiting in memory while their groups
> fill: at `M = 1` with the default groups, up to about 107 × `--batch-size`
> reads **per worker** (≈110,000 at `--batch-size 1024`), i.e. up to about
> 5.6 GB of signal per worker (`chunk_size` 54), so up to about 22 GB with the
> default 4 workers. Check that the machine has the RAM to spare, or lower
> `--num-workers`; `infer-multi` needs this once per GPU.

> 💡 On macOS and Windows the worker processes start by re-importing your
> script, so Python scripts that call `predict()` need the usual
> `if __name__ == "__main__":` guard (or pass `num_workers=0`). On Linux, and
> in notebooks, nothing is needed.

</details>

## 1.2 Working with results

Inference produces a **container** of reads (in RAM or on disk) holding
**per-read objects**. Both come in two interchangeable forms.

- **Containers** — `InferenceResults` (in memory) and `ZIRReader` (on disk) share
  the same access interface: `read_ids`, `get(read_id)`, membership, and
  iteration over read objects.
- **Read objects** — `ReadResultDetailed` (full) and `ReadResult` (compressed)
  share the `ReadResultLike` interface: `read_id`, `classification_pred`,
  `variable_region_range`, `copy()`.

### In memory — `InferenceResults`

Returned by `predict(..., return_results=True)`.

```python
# Access / membership
read_result = results["read_abc123"]      # -> read object (raises KeyError if absent)
maybe       = results.get("read_abc123")  # -> read object or None
"read_abc123" in results                  # -> bool

# Enumerate
results.read_ids            # List[str] of all read IDs
len(results)                # number of reads
for r in results: ...       # iterates over read OBJECTS (not IDs)
for rid, r in results.items(): ...

# Label index -> class-name mapping (from the config)
results.label_names

# Summary statistics
results.summary()           # {num_reads, chunk_size, model_name, inference_time}

# Persist to the ZIR archive format for later
results.save_zir("/path/to/results.zir", shard_size=None)
```

### On disk — `ZIRReader`

Reads back a `.zir` written by `predict(output_path=...)`, `save_zir(...)`, or the
CLI. Same access interface as `InferenceResults`, so the same loops work.

```python
from trnazap import ZIRReader

with ZIRReader("/path/to/results.zir") as store:
    rids        = store.read_ids               # List[str]
    read_result = store.get("read_abc123")     # -> read object or None
    strict      = store.get_read("read_abc123")# same, but raises on a missing read

    for r in store.reads():                    # stream all reads (optionally reads(selection={...}))
        ...
```

`ZIRReader` also accepts a **list of `.zir` files** (e.g. the shards produced by
`infer-multi`), presenting them as one combined store:

```python
store = ZIRReader(["results_0.zir", "results_1.zir", "results_2.zir"])
```

### The read object — `ReadResultDetailed` vs `ReadResult`

Which form the reads take is set at inference time by `save_raw`
(`save_raw=True` / `--save-raw` → detailed; default → compressed). Both are
yielded transparently by `InferenceResults` and `ZIRReader`.

**Shared members** (`ReadResultLike` — available on either form):

```python
r.read_id
r.classification_pred     # top predicted class index, or None
r.variable_region_range   # (start, end) signal indices; (-1, -1) if none found
r.region_method           # how variable_region_range was found (see "Variable region")
r.copy()

results.label_names[r.classification_pred]   # map index -> class name
```

**`ReadResultDetailed`** (full — `save_raw=True`) additionally exposes logits,
probabilities and predictions for all three tasks (**classification**,
**segmentation**, **fragmentation**):

```python
# Classification (read-level)
r.classification_probs         # softmax probabilities
r.topk_classes(k=3)            # top-k class indices, largest first

# Segmentation (per-chunk)
r.segmentation_preds           # np.ndarray of class indices per chunk
r.segmentation_probs           # per-chunk softmax probabilities

# Fragmentation
r.fragmentation_pred
r.fragmentation_probs

# Grouped views (dicts keyed by 'classification' / 'segmentation' / 'fragmentation')
r.preds
r.probs
r.logits

# Variable region by another method than the one used at inference
r.get_variable_region_range("viterbi")     # "first_last", "max_sum" or "viterbi"
```

> ⚠️ `r.get_smoothed_segmentation_preds()` (CRF smoothing) is deprecated. For the
> CRF variable region use `r.get_variable_region_range("viterbi")`, which gives
> the same region.

**`ReadResult`** (compressed — the default) keeps only a small summary and drops
the per-chunk arrays, probabilities and logits:

```python
r.top3_classes            # np.ndarray of the top-3 class indices (largest first)
r.classification_pred     # == top3_classes[0]
r.variable_region_range   # found at inference time, by r.region_method
r.fragmented              # bool: was the read predicted fragmented?
```

> 💡 To use detailed-only members after inference, guard with
> `isinstance(r, ReadResultDetailed)` — compressed reads won't have them.

### Variable region

The model labels every chunk of a read as tRNA, 3′ adapter, 5′ adapter or
trimmed start. `variable_region_range` turns those labels into one stretch of
signal, in one of three ways (`region_method=` in Python, `--region-method` on
the command line):

| Method | How the region is found |
|---|---|
| `max_sum` (default) | The stretch the model most consistently calls tRNA, weighted by how confident it is. A stray chunk called tRNA far from the rest is ignored; a short dip inside the tRNA is bridged. |
| `viterbi` | The best labelling of the whole read in which the segments follow their order along the read (3′ adapter, tRNA, 5′ adapter), each as one piece. Same result as CRF smoothing. A read with both adapters always gets a region. |
| `first_last` | From the first to the last chunk called tRNA. One stray chunk stretches the region to it. This was the only method before `region_method` existed. |

About 1 read in 70 has stray tRNA chunks. On held-out reads with known
tRNA positions, `max_sum` and `viterbi` were closer to the true region than
`first_last` about twice as often as they were further from it. Most reads get
the same region from every method.

- **Recorded in the output.** The method is stored in the run's metadata
  (`results.metadata.region_method`) and on every read (`r.region_method`).
  Archives written before this option existed read as `first_last`, which is
  what they used. Archives made with different methods can't be opened
  together.
- **Switching later.** Detailed reads (`--save-raw`) keep everything needed:
  `r.get_variable_region_range("viterbi")` gives the region by any method.
  Compressed reads store only the region itself, so the method can't be
  changed after inference.
- **Older trnazap versions** don't know about the method: opening a detailed
  archive made with `max_sum` or `viterbi`, they compute `first_last` regions.

## 1.3 Inference visualization

Inference visualization is provided through the **Python API** class
`ZAPInferenceVisualizer`, which plots a read's raw signal together with the
model's predicted segments. The constructor takes the **POD5 path(s)** (so it
can load the raw signal), and `visualize(...)` takes **read objects**
(`ReadResultDetailed` / `ReadResult`), not read-id strings.

```python
from trnazap import Inference, ZAPInferenceVisualizer

pod5_pth   = "data.pod5"
config_pth = "configs/zap_s54_c79_BIOyeast_fragmented.yaml"

results = Inference(config_pth, device="cuda", save_raw=True).predict(pod5_pth)

vis = ZAPInferenceVisualizer(pod5_pth, config=config_pth)

# Single read -> one Figure; list of reads -> list of Figures
fig  = vis.visualize(results["read_abc123"])
figs = vis.visualize([results[r] for r in results.read_ids[:5]])
```

`visualize(...)` accepts:

- `plot_variable_region` (default `True`) — add a track with the read's variable
  region, found by the read's region method (`apply_crf_smoothing`, the old name,
  still works but is deprecated)
- `plot_probabilities` (default `True`)
- `plot_signal` (default `True`)
- `ground_truth_segmentations` — optional list of per-chunk ground-truth labels
- `figure_size` (default `(16, 8)`)

> ℹ️ Run inference with `save_raw=True` for the richest plots — the segmentation
> overlay and probability track need the detailed reads. A `trnazap
> inference_visualize` CLI subcommand is registered but **not yet implemented**;
> use the Python API above for now.

# 2. Alignment

## 2.1 `trnazap align`

Aligns inferred reads against the reference tRNA database, combining a
basecalled BAM with one or more `.zir` inference archives (e.g. the shards from
`infer-multi`).

```bash
trnazap align \
  --unaligned_bam ./data/yeast/yeast_unaligned_dorado_1.0.0.emit_moves.calmd.bam \
  --inference     ./data/yeast/yeast_zap_inference.zir \
  --out_dir       ./data/yeast \
  --out_pre       yeast_aligned_zap \
  --model         yeast \
  --threads       4
```

| Flag | Description |
|------|-------------|
| `--unaligned_bam`, `-ub` | Basecalled BAM paired with the POD5 input (**required**) |
| `--inference`, `-i` | One or more `.zir` inference results (**required**; accepts multiple runs/shards) |
| `--out_dir`, `-od` | Output directory (created if missing) (**required**) |
| `--out_pre`, `-op` | Prefix prepended to output files (**required**) |
| `--model`, `-m` | Target substrate: `yeast` or `e_coli` (default: `e_coli`) |
| `--ivt_alignment` | Use the IVT scoring profile for the substrate instead of the biological one |
| `--threads`, `-t` | Worker threads (default: `8`) |
| `--secondary`, `-s` | Also align the second-highest classification and keep the better alignment |
| `--ident_threshold` | Minimum identity for a read to be kept (default: per-model profile) |
| `--wf_gap_open` / `--wf_gap_extend` | Wagner-Fisher gap costs, positive penalizes (defaults: per-model profile) |
| `--sw_gap_open` / `--sw_gap_extend` | Smith-Waterman gap scores, negative penalizes (defaults: per-model profile) |
| `--sw_match` / `--sw_mismatch` | Smith-Waterman match / mismatch scores (defaults: per-model profile) |

### Scoring profiles

Scoring defaults come from a profile selected by the substrate (`--model`) and
whether the sample is in vitro transcribed (`--ivt_alignment`). Profiles live in
[`alignment_defaults.py`](./src/trnazap/aligner/alignment_functions/alignment_defaults.py)
and are named after the checkpoint convention used in `configs/`, so a profile
can be checked against the model that produced the inference archive:

| `--model` | `--ivt_alignment` | Profile |
|-----------|-------------------|---------|
| `e_coli`  | omitted           | `BIOecoli` |
| `e_coli`  | set               | `IVTecoli` |
| `yeast`   | omitted           | `BIOyeast` |
| `yeast`   | set               | `IVTyeast` |

All four profiles currently carry the same values:

| Parameter | Value |
|-----------|-------|
| `wf_gap_open` / `wf_gap_extend` | `1.0` / `0.7` |
| `sw_gap_open` / `sw_gap_extend` | `-6.0` / `-3.0` |
| `sw_match` / `sw_mismatch` | `3.0` / `-3.0` |
| `ident_threshold` | `0.75` |

> ⚠️ The IVT and biological profiles are **not yet differentiated** — they hold
> identical values, so `--ivt_alignment` currently changes only the profile
> recorded in the run log and the output BAM `PG` tag. The distinction exists so
> that measured per-substrate-type values have a home.

The two algorithms use opposite scoring conventions and their parameters are not
interchangeable. Wagner-Fisher `wf_*` values are edit **costs** that are
minimized, so positive values penalize. Smith-Waterman `sw_*` values are
**scores** that are summed and maximized, so rewards are positive and penalties
negative — including `sw_mismatch`.

Passing any scoring flag explicitly overrides that one field of the profile and
leaves the rest untouched. The resolved profile name and every final value are
printed at the start of each run and written to the output BAM `PG` tag.

## 2.2 `trnazap alignment_visualize`

Generates comparison figures between an existing aligner (e.g. `bwa`) and the
tRNA-zap alignment.

```bash
trnazap alignment_visualize \
  --model      yeast \
  --out_dir    ./comparison_results/yeast/ \
  --out_prefix yeast_ \
  --bwa_path   ./data/yeast/yeast_aligned_bwa.bam \
  --zap_path   ./data/yeast/yeast_aligned_zap.sorted.bam \
  --threads    8
```

| Flag | Description |
|------|-------------|
| `--model`, `-m` | `yeast`, `e_coli` or `human` (**required**) |
| `--out_dir`, `-od` | Output directory (**required**) |
| `--out_prefix`, `-op` | Output file prefix (**required**) |
| `--bwa_path` | Existing BWA alignment BAM |
| `--zap_path` | tRNA-zap alignment BAM |
| `--threads`, `-t` | Worker threads (default: `8`) |
| `--reference` | Custom BWA reference FASTA (overrides the bundled reference for the selected model) |

# End-to-end example

A complete, runnable pipeline (infer → align → visualize) for the bundled yeast
and E. coli data lives in [`example/`](./example):

- [`example/run_example_yeast.sh`](./example/run_example_yeast.sh) — yeast, using
  `zap_s54_c79_BIOyeast_fragmented`
- [`example/run_example_ecoli.sh`](./example/run_example_ecoli.sh) — E. coli, using
  `zap_s54_c51_BIOecoli_fragmented`

The scripts use paths relative to `example/`, so run them from there:

```bash
cd example
bash run_example_yeast.sh
bash run_example_ecoli.sh
```

Outputs are written to `example/data/<sample>/` (`.zir` inference archive and
`*_aligned_zap.sorted.bam`) and `example/bwa_mem_vs_zap_comp_results/<sample>/`
(comparison tables and plots).
