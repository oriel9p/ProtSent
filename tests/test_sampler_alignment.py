"""Different dataset losses must run on the same step on every DDP rank."""

from itertools import accumulate

import pytest
import torch
from accelerate.data_loader import BatchSamplerShard
from sentence_transformers.base.sampler import (
    ProportionalBatchSampler,
    RoundRobinBatchSampler,
)
from torch.utils.data import BatchSampler, ConcatDataset, SequentialSampler

from protein_pipeline import (
    RankAlignedBatchSampler,
    _estimate_multidataset_steps_per_epoch,
)


@pytest.mark.parametrize("world_size", (2, 3, 4))
@pytest.mark.parametrize("mode", ("round_robin", "proportional"))
def test_complete_same_dataset_batches_and_exact_epoch_length(world_size, mode):
    batch_size = 4
    sizes = [44, 28, 37, 21]
    datasets = [range(size) for size in sizes]
    combined = ConcatDataset(datasets)
    batches = [BatchSampler(SequentialSampler(ds), batch_size, drop_last=True) for ds in datasets]

    def shards(sampler):
        return [list(BatchSamplerShard(sampler, num_processes=world_size, process_index=rank,
                                       split_batches=False, even_batches=False))
                for rank in range(world_size)]

    ends = list(accumulate(sizes))

    def training_sources(per_rank):
        return [{next(i for i, end in enumerate(ends) if batch[0] < end) for batch in step}
                for step in zip(*per_rank)]

    baseline_type = RoundRobinBatchSampler if mode == "round_robin" else ProportionalBatchSampler
    baseline = baseline_type(combined, batches, generator=torch.Generator())
    assert any(len(sources) > 1 for sources in training_sources(shards(baseline)))

    aligned = RankAlignedBatchSampler(combined, batches, generator=torch.Generator(),
                                      world_size=world_size, sampler_mode=mode)
    per_rank = shards(aligned)
    steps, global_batches, _ = _estimate_multidataset_steps_per_epoch(
        dict(enumerate(datasets)), batch_size, world_size, mode, drop_last=True, align_ranks=True,
    )
    assert len(aligned) == len(list(aligned)) == global_batches
    assert all(len(shard) == steps for shard in per_rank)
    assert all(len(sources) == 1 for sources in training_sources(per_rank))
    assert len({i for shard in per_rank for batch in shard for i in batch}) == global_batches * batch_size
    assert shards(aligned) == per_rank
