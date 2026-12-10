import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import transformers

if not hasattr(transformers, "EsmcForMaskedLM"):
    pytest.skip("The campaign uses its native ESM-C runtime", allow_module_level=True)

from campaign.train_foundation import (
    PAIR_COLUMNS,
    ParquetRows,
    ProteinFoundation,
    mask_for_mlm,
    ordered_manifest,
    pair_batch,
    parse_args,
    residue_mask,
    train,
)


def test_pair_cursor_preserves_deferred_rows_across_shard_append(tmp_path):
    original = tmp_path / "pairs-010.parquet"
    new = tmp_path / "pairs-000.parquet"
    pq.write_table(
        pa.table(
            {
                "sequence_a": [
                    "ACDEFGYS",
                    "LKMNPQRT",
                    "QRSTVWYA",
                    "CDEFGHIA",
                    "LMNPQRAS",
                ],
                "sequence_b": [
                    "ACDEFGYV",
                    "NPQRSTVW",
                    "KLMNPQRS",
                    "PQRSTVWY",
                    "TACDEFGH",
                ],
                "group_id": ["a", "a", "b", "c", "d"],
                "pair_id": ["0", "1", "2", "3", "4"],
            }
        ),
        original,
        row_group_size=2,
    )
    pq.write_table(
        pa.table(
            {
                "sequence_a": ["AEFGHKLM", "LNPQRSTW"],
                "sequence_b": ["CDFGHLMN", "QRSTVWYY"],
                "group_id": ["e", "f"],
                "pair_id": ["5", "6"],
            }
        ),
        new,
    )
    stream = ParquetRows([original], PAIR_COLUMNS)
    first, pending, skipped, clipped = pair_batch(stream, [], 2, 8)
    assert [row[3] for row in first] == ["1", "2"]
    assert skipped == 1
    assert clipped == 2

    # The new shard sorts before the original and must still be appended.
    manifest = ordered_manifest([[new, 2, 1], [original, 5, 1]], [[original, 5, 1]])
    resumed = ParquetRows([item[0] for item in manifest], PAIR_COLUMNS, stream.offset)
    second, pending, _, _ = pair_batch(resumed, pending, 2, 16)
    third, _, _, _ = pair_batch(resumed, pending, 2, 16)
    assert [row[3] for row in second + third] == ["3", "4", "5", "6"]

    # A pair that is identical after prefix truncation is valid with longer context.
    long_stream = ParquetRows([original], PAIR_COLUMNS)
    long_batch, deferred, _, clipped = pair_batch(long_stream, [], 2, 16)
    assert [row[3] for row in long_batch] == ["0", "2"]
    assert [row[3] for row in deferred] == ["1"]
    assert clipped == 0


def test_masked_head_and_pooling_use_only_real_residues():
    config = transformers.EsmcConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=32,
    )
    model = ProteinFoundation(
        transformers.EsmcForMaskedLM(config),
        transformers.EsmcTokenizer(),
        projected=True,
    )
    features = model.tokenize(["ACG", "WLTASQ"], max_tokens=16)
    inputs, indices, targets, weights = mask_for_mlm(
        features, model, torch.Generator().manual_seed(19)
    )
    assert residue_mask(features).flatten()[indices].all()
    assert torch.equal(targets, features["input_ids"].flatten()[indices])
    assert (
        inputs["input_ids"].flatten()[indices] == model.tokenizer.mask_token_id
    ).all()
    assert weights.sum().item() == pytest.approx(2)
    native = model.mlm(**inputs).logits.flatten(0, 1)[indices]
    torch.testing.assert_close(model(inputs, indices), native)
    readouts = model.readouts(features)
    assert readouts["residue_mask"].sum(dim=1).tolist() == [3, 6]
    torch.testing.assert_close(
        readouts["feature_embedding"], readouts["search_embedding"]
    )
    model(inputs, indices).sum().backward()
    assert model.mlm.lm_head.decoder.weight.grad.abs().sum() > 0


def test_exhausted_stage_saves_checkpoint_without_releasing_dependent_jobs(
    tmp_path, monkeypatch
):
    config = transformers.EsmcConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=32,
    )
    base, output = tmp_path / "base", tmp_path / "trained"
    transformers.EsmcForMaskedLM(config).save_pretrained(base)
    transformers.EsmcTokenizer().save_pretrained(base)
    pairs, mlm = tmp_path / "pairs.parquet", tmp_path / "mlm.parquet"
    pq.write_table(
        pa.table(
            {
                "sequence_a": ["ACDEFGHI", "QRSTVWYA"],
                "sequence_b": ["ACDEFGHM", "QRSTVWYG"],
                "group_id": ["a", "b"],
                "pair_id": ["0", "1"],
            }
        ),
        pairs,
    )
    pq.write_table(
        pa.table({"sequence": ["ACDEFGHI"] * 16, "id": list(map(str, range(16)))}), mlm
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--base-model",
            str(base),
            "--output-dir",
            str(output),
            "--pairs",
            str(pairs),
            "--mlm",
            str(mlm),
            "--max-tokens",
            "16",
            "--mlm-tokens",
            "64",
            "--global-pairs",
            "2",
            "--steps",
            "2",
        ],
    )
    with pytest.raises(RuntimeError, match="Saved partial stage at cycle 1 of 2"):
        train(parse_args(), 0, 1, torch.device("cpu"))
    status = json.loads((output / "status.json").read_text())
    assert status["reason"] == "pairs_exhausted"
    assert (output / "checkpoint-00000001" / "trainer_state.pt").is_file()

    # Extend the stream from the saved optimizer and cursor with a larger batch.
    extra = tmp_path / "extra.parquet"
    pq.write_table(
        pa.table(
            {
                "sequence_a": ["AAAC", "CCCD", "DDDE", "EEEF"],
                "sequence_b": ["AAAD", "CCCE", "DDDF", "EEEG"],
                "group_id": list("cdef"),
                "pair_id": list("2345"),
                "afdb50_a": list("abcd"),
                "afdb50_b": list("efgh"),
            }
        ),
        extra,
    )
    args = parse_args()
    args.resume = Path(status["checkpoint"])
    args.output_dir = tmp_path / "more"
    args.pairs.append(str(extra))
    args.global_pairs = 4
    args.weight_in_batch_negatives = True
    args.cached_minibatch = 2
    with pytest.raises(ValueError, match="global_pairs"):
        train(args, 0, 1, torch.device("cpu"))
    args.resize_pair_batch = True
    train(args, 0, 1, torch.device("cpu"))
    saved = json.loads((args.output_dir / "status.json").read_text())
    latest = torch.load(
        Path(saved["checkpoint"]) / "trainer_state.pt", weights_only=True
    )
    assert saved["step"] == 2 and saved["advanced_steps"] == 1
    assert latest["pair_offset"] == 6 and latest["global_pairs"] == 4


def test_harder_negatives_defer_shared_sequence_clusters():
    def pairs():
        return [
            ("AAAA", "AAAC", "group1", "p1", "cluster1", "cluster2"),
            ("CCCC", "CCCA", "group2", "p2", "cluster3", "cluster1"),
            ("DDDD", "DDDE", "group3", "p3", "cluster4", "cluster5"),
        ]

    batch, pending, _, _ = pair_batch(None, pairs(), 2, 16, distinct_clusters=True)
    assert [entry[3] for entry in batch] == ["p1", "p3"]
    assert [entry[3] for entry in pending] == ["p2"]
    assert [entry[3] for entry in pair_batch(None, pairs(), 2, 16)[0]] == ["p1", "p2"]
