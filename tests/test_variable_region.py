"""Tests for locating the variable region (region_method: first_last, max_sum, viterbi)."""
import json
import struct
import warnings
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pod5
import pytest
import torch

from trnazap.io import ZIRReader, ZIRWriter
from trnazap.io.archive_format import FORMAT_VERSION, HEADER_SIZE, MAGIC_BYTES
from trnazap.inference.pod5_inferer import Inference
from trnazap.inference.single_read_inferer import SingleReadInference
from trnazap.storages import InferenceMetadata, ReadResult, ReadResultDetailed
from trnazap.utils.variable_region import (
    REGION_METHODS, SEGMENT_ORDER, locate_variable_region,
)

POD5 = Path(__file__).resolve().parents[1] / "example" / "data" / "ecoli" / "ecoli.pod5"
needs_pod5 = pytest.mark.skipif(not POD5.exists(), reason="example POD5 not available")
CONFIG = dict(
    chunk_size=18, max_seq_len=1000, num_classification_classes=5,
    num_segmentation_classes=4, num_heads=2, num_layers=1, hidden_size=16,
    dim_feedforward=32, norm_first=False, float_dtype="float32",
    label_names={i: f"tRNA-{i}" for i in range(5)},
)


# ---------------------------------------------------------------- references


def kadane(logits):
    """Plain-loop maximum subarray of the tRNA log-odds; None if no positive stretch."""
    x = logits.astype(np.float64)
    others = np.delete(x, 0, axis=1)
    m = others.max(1)
    score = x[:, 0] - (m + np.log(np.exp(others - m[:, None]).sum(1)))
    best, best_rng, cur, cur_start = -np.inf, None, 0.0, 0
    for t, s in enumerate(score):
        if cur <= 0:
            cur, cur_start = s, t
        else:
            cur += s
        if cur > best:
            best, best_rng = cur, (cur_start, t)
    return best_rng if best > 0 else None


def stepwise_viterbi(logits):
    """Token-by-token Viterbi with CRFSmoother's transitions; returns the label path."""
    C = logits.shape[1]
    trans = np.full((C, C), -np.inf)
    for a in range(C):
        trans[a, a] = 0
    for a, b in zip(SEGMENT_ORDER, SEGMENT_ORDER[1:]):
        trans[a, b] = 0
    x = logits.astype(np.float64)
    score, back = x[0].copy(), np.zeros((len(x), C), dtype=int)
    for t in range(1, len(x)):
        cand = score[:, None] + trans
        back[t] = cand.argmax(0)
        score = cand.max(0) + x[t]
    path = [int(score.argmax())]
    for t in range(len(x) - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    return np.array(path[::-1])


def first_last(labels):
    idx = np.where(labels == 0)[0]
    return (int(idx[0]), int(idx[-1])) if idx.size else None


def _batch(rng, n, T, scale=3.0, min_len=0):
    """Random logits with junk in the padding, and random lengths."""
    arr = (rng.standard_normal((n, T, 4)) * scale).astype(np.float32)
    lengths = rng.integers(min_len, T + 1, n)
    return arr, lengths


def _as_range(row):
    return None if row[0] < 0 else (int(row[0]), int(row[1]))


def _samples(tokens, chunk):
    """Token range -> the (start, end) sample range a read reports; (-1, -1) if none."""
    return (-1, -1) if tokens is None else (tokens[0] * chunk, (tokens[1] + 1) * chunk - 1)


# ---------------------------------------------------------------- the batched function


@pytest.mark.parametrize("T", [1, 2, 3, 7, 40])
def test_max_sum_matches_kadane(T):
    arr, lengths = _batch(np.random.default_rng(T), 200, T)
    out = locate_variable_region(torch.from_numpy(arr), lengths, "max_sum").numpy()
    for i, n in enumerate(lengths):
        assert _as_range(out[i]) == (kadane(arr[i, :n]) if n else None)


@pytest.mark.parametrize("T", [1, 2, 3, 7, 40])
def test_viterbi_matches_stepwise_viterbi(T):
    arr, lengths = _batch(np.random.default_rng(100 + T), 200, T)
    out = locate_variable_region(torch.from_numpy(arr), lengths, "viterbi").numpy()
    for i, n in enumerate(lengths):
        assert _as_range(out[i]) == (first_last(stepwise_viterbi(arr[i, :n])) if n else None)


def test_viterbi_matches_crf_smoother():
    from trnazap.utils import CRFSmoother
    crf = CRFSmoother(num_tags=4)
    arr, lengths = _batch(np.random.default_rng(7), 100, 60, min_len=1)
    out = locate_variable_region(torch.from_numpy(arr), lengths, "viterbi").numpy()
    for i, n in enumerate(lengths):
        assert _as_range(out[i]) == first_last(crf.decode(arr[i, :n]))


@pytest.mark.parametrize("T", [1, 5, 40])
def test_first_last_matches_argmax(T):
    arr, lengths = _batch(np.random.default_rng(200 + T), 200, T)
    out = locate_variable_region(torch.from_numpy(arr), lengths, "first_last").numpy()
    for i, n in enumerate(lengths):
        assert _as_range(out[i]) == (first_last(arr[i, :n].argmax(1)) if n else None)


def _logits_from_labels(labels, confidence=6.0):
    x = np.zeros((len(labels), 4), dtype=np.float32)
    x[np.arange(len(labels)), labels] = confidence
    return x


def _region(labels, method):
    seg = torch.from_numpy(_logits_from_labels(np.array(labels)))[None]
    return _as_range(locate_variable_region(seg, [len(labels)], method)[0].numpy())


def test_stray_tokens_and_dips():
    # 1 1 2 2 | tRNA 4..11 with a 1-token dip at 8 | 3 3 3 3 3 | stray tRNA token at 17 | 3
    labels = [1, 1, 2, 2, 0, 0, 0, 0, 3, 0, 0, 0, 3, 3, 3, 3, 3, 0, 3]
    assert _region(labels, "first_last") == (4, 17)   # stretched to the stray token
    assert _region(labels, "max_sum") == (4, 11)      # stray left out, dip bridged
    assert _region(labels, "viterbi") == (4, 11)


def test_dip_not_worth_bridging():
    # A 2-token dip (about -12) followed by 2 tRNA tokens (about +9.8): max_sum stops
    labels = [1, 2, 0, 0, 0, 0, 3, 3, 0, 0, 3, 3]
    assert _region(labels, "max_sum") == (2, 5)


def test_no_trna_and_empty_reads():
    seg = torch.from_numpy(_logits_from_labels(np.array([1, 1, 2, 2])))[None]
    for m in REGION_METHODS:
        assert locate_variable_region(seg, [4], m).tolist() == [[-1, -1]]
        assert locate_variable_region(seg, [0], m).tolist() == [[-1, -1]]


def test_viterbi_forces_trna_between_adapters():
    # 2 -> 3 is not an allowed move, so the path has to pass through tRNA (as CRFSmoother does)
    labels = [1, 2, 3, 3]
    assert _region(labels, "max_sum") is None
    assert _region(labels, "viterbi") is not None


def test_float16_input():
    arr, lengths = _batch(np.random.default_rng(3), 50, 30, min_len=1)
    half = torch.from_numpy(arr).half()
    for m in REGION_METHODS:
        got = locate_variable_region(half, lengths, m)
        want = locate_variable_region(half.double(), lengths, m)
        assert torch.equal(got, want)


def test_unknown_method_rejected():
    with pytest.raises(ValueError, match="region_method"):
        locate_variable_region(torch.zeros(1, 3, 4), [3], "crf")


# ---------------------------------------------------------------- read results


def _detailed(rng, n=40, **kw):
    return ReadResultDetailed(
        read_id="r", _logits={"segmentation": (rng.standard_normal((n, 4)) * 3).astype(np.float32),
                              "classification": rng.standard_normal(5).astype(np.float32)},
        num_chunks=n, chunk_size=18, cropped=False, **kw,
    )


def test_read_default_is_first_last_and_unchanged():
    r = _detailed(np.random.default_rng(0))
    assert r.region_method == "first_last"
    assert r.variable_region_range == _samples(first_last(r.segmentation_preds), 18)


@pytest.mark.parametrize("method", REGION_METHODS)
def test_read_region_matches_batched_function(method):
    rng = np.random.default_rng(1)
    reads = [_detailed(rng, n) for n in (5, 17, 40)]
    T = 40
    arr = np.zeros((3, T, 4), np.float32)
    for i, r in enumerate(reads):
        arr[i, : r.num_chunks] = r.segmentation_logits
    batch = locate_variable_region(torch.from_numpy(arr), [r.num_chunks for r in reads], method)
    for r, (first, last) in zip(reads, batch.tolist()):
        want = (-1, -1) if first < 0 else (first * 18, (last + 1) * 18 - 1)
        assert r.get_variable_region_range(method) == want


def test_precomputed_region_is_used_and_carried():
    r = _detailed(np.random.default_rng(2), region_method="max_sum", _variable_region=(36, 89))
    assert r.variable_region_range == (36, 89)
    c = r.copy()
    assert (c.region_method, c.variable_region_range) == ("max_sum", (36, 89))
    s = r.to_compressed()
    assert (s.region_method, s.variable_region_range) == ("max_sum", (36, 89))
    assert s.copy().region_method == "max_sum"


def test_read_method_switch():
    r = _detailed(np.random.default_rng(3), region_method="viterbi")
    assert r.variable_region_range == r.get_variable_region_range("viterbi")
    assert r.get_variable_region_range("first_last") == _samples(first_last(r.segmentation_preds), 18)


def test_old_region_methods_are_deprecated_but_unchanged():
    r = _detailed(np.random.default_rng(5))
    with pytest.deprecated_call():
        assert r._locate_region_of_interest(r.segmentation_preds, 0) == r.get_variable_region_range("first_last")
    pytest.importorskip("torchcrf")
    with pytest.deprecated_call():
        smoothed, region = r.get_smoothed_segmentation_preds(return_variable_region_range=True)
    assert region == r.get_variable_region_range("viterbi")
    assert region == _samples(first_last(np.asarray(smoothed)), 18)


def test_reads_reject_unknown_method():
    with pytest.raises(ValueError):
        _detailed(np.random.default_rng(4), region_method="crf")
    with pytest.raises(ValueError):
        ReadResult(read_id="r", top3_classes=np.array([1]), variable_region_range=(0, 1),
                   fragmented=None, num_chunks=1, chunk_size=18, cropped=False, region_method="crf")
    with pytest.raises(ValueError):
        _detailed(np.random.default_rng(4)).get_variable_region_range("crf")


# ---------------------------------------------------------------- archives


def _metadata(**kw):
    return InferenceMetadata(
        chunk_size=18, max_seq_len=200, model_name="tRNAZAPFormer",
        num_classification_classes=5, num_segmentation_classes=4,
        label_names={str(i): f"tRNA-{i}" for i in range(5)},
        batch_size=2, device="cpu", float_dtype="float32", **kw,
    )


def _write(path, reads, meta):
    with ZIRWriter(path, meta) as w:
        for r in reads:
            w.add_result(r)


def _drop_region_method_from_header(path):
    """Make the header look like one written before region_method existed."""
    meta = asdict(_metadata())
    del meta["region_method"]
    with open(path, "r+b") as f:
        f.seek(len(MAGIC_BYTES) + 4)
        (count,) = struct.unpack("<I", f.read(4))
        body = json.dumps(meta).encode()
        f.seek(0)
        f.write(MAGIC_BYTES + struct.pack("<III", FORMAT_VERSION, count, len(body)) + body)
        f.write(b"\x00" * (HEADER_SIZE - f.tell()))


def test_metadata_defaults_to_first_last():
    assert InferenceMetadata.from_dict({k: v for k, v in asdict(_metadata()).items()
                                        if k != "region_method"}).region_method == "first_last"


@pytest.mark.parametrize("compressed", [False, True])
def test_old_archives_read_as_first_last(tmp_path, compressed):
    reads = [_detailed(np.random.default_rng(i)) for i in range(3)]
    path = tmp_path / "old.zir"
    _write(path, [r.to_compressed() if compressed else r for r in reads], _metadata())
    _drop_region_method_from_header(path)
    with ZIRReader(path) as reader:
        assert reader.metadata.region_method == "first_last"
        back = list(reader)
    for orig, got in zip(reads, back):
        assert got.region_method == "first_last"
        assert tuple(got.variable_region_range) == orig.get_variable_region_range("first_last")


def test_raw_archive_recomputes_with_its_method(tmp_path):
    reads = [_detailed(np.random.default_rng(i), region_method="max_sum") for i in range(5)]
    path = tmp_path / "raw.zir"
    _write(path, reads, _metadata(region_method="max_sum"))
    with ZIRReader(path) as reader:
        assert reader.metadata.region_method == "max_sum"
        for orig, got in zip(reads, reader):
            assert got.region_method == "max_sum"
            assert got.variable_region_range == orig.get_variable_region_range("max_sum")


def test_summary_archive_keeps_stored_range(tmp_path):
    reads = [_detailed(np.random.default_rng(i), region_method="viterbi").to_compressed()
             for i in range(5)]
    path = tmp_path / "summary.zir"
    _write(path, reads, _metadata(region_method="viterbi"))
    with ZIRReader(path) as reader:
        for orig, got in zip(reads, reader):
            assert got.region_method == "viterbi"
            assert tuple(got.variable_region_range) == tuple(orig.variable_region_range)


def test_mixed_methods_refused_but_old_and_first_last_mix(tmp_path):
    reads = [_detailed(np.random.default_rng(0))]
    _write(tmp_path / "old.zir", reads, _metadata())
    _drop_region_method_from_header(tmp_path / "old.zir")
    _write(tmp_path / "fl.zir", reads, _metadata(region_method="first_last"))
    _write(tmp_path / "ms.zir", reads, _metadata(region_method="max_sum"))
    with ZIRReader([tmp_path / "old.zir", tmp_path / "fl.zir"]) as reader:
        assert len(reader) == 2
    with pytest.raises(ValueError, match="region_method"):
        ZIRReader([tmp_path / "old.zir", tmp_path / "ms.zir"])


# ---------------------------------------------------------------- engines


def _engine(**kw):
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Inference(CONFIG, device="cpu", num_workers=0, **kw)


def test_engine_default_is_max_sum_and_rejects_unknown():
    assert _engine().region_method == "max_sum"
    with pytest.raises(ValueError, match="region_method"):
        _engine(region_method="crf")


@needs_pod5
@pytest.mark.parametrize("method", REGION_METHODS)
def test_engine_batch_regions_match_per_read(method):
    engine = _engine(region_method=method, save_raw=True)
    results = engine.predict(POD5, batch_size=16, show_progress=False)
    assert results.metadata.region_method == method
    for r in results:
        assert r.region_method == method
        # every method, first_last included, is computed for the whole batch during inference
        assert r._variable_region is not None
        # computed for the whole batch during inference == computed from the read alone
        assert r.variable_region_range == r.get_variable_region_range(method)


@needs_pod5
def test_engine_compressed_results_carry_method(tmp_path):
    engine = _engine(region_method="viterbi")
    out = tmp_path / "out.zir"
    engine.predict(POD5, output_path=out, batch_size=16, show_progress=False)
    with ZIRReader(out) as reader:
        assert reader.metadata.region_method == "viterbi"
        assert all(r.region_method == "viterbi" for r in reader)


@needs_pod5
def test_single_read_inference_uses_method():
    with pod5.Reader(POD5) as r:
        read_id = str(next(r.reads()).read_id)
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        engine = SingleReadInference(CONFIG, device="cpu", region_method="viterbi")
    result = engine.predict(POD5, read_id)
    assert result.region_method == "viterbi"
    assert result.variable_region_range == result.get_variable_region_range("viterbi")
