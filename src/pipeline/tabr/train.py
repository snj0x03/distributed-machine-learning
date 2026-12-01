
import os
import argparse
import numpy as np
import torch
import torch.distributed as dist

from torch.nn.parallel import DistributedDataParallel as DDP
from petastorm.reader import make_batch_reader

from model import TabR


def initialize_distributed():
    # TorchDistributor launches processes using torchrun.
    dist.init_process_group(backend="nccl")

    rank = dist.get_rank()
    world_size = dist.get_world_size()

    local_rank = int(os.environ["LOCAL_RANK"])

    torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}")

    return rank, world_size, device


def load_data(path, rank, world_size, batch_size):

    return make_batch_reader(
        path,
        num_epochs=1,
        workers_count=4,
        reader_pool_type="thread",
        cur_shard=rank,
        shard_count=world_size,
        shuffle_row_groups=True
    )


def train(args):

    rank, world_size, device = initialize_distributed()

    model = TabR(
        input_dim=args.input_dim,
        num_classes=args.num_classes,
        hidden_dim=128
    ).to(device)

    model = DDP(
        model,
        device_ids=[device.index]
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001
    )

    for epoch in range(args.epochs):

        model.train()

        total_loss = 0
        steps = 0

        with load_data(
            args.train_path,
            rank,
            world_size,
            args.batch_size
        ) as reader:

            for batch in reader:

                x = torch.as_tensor(
                    np.stack(batch["features"].to_numpy()),
                    dtype=torch.float32,
                    device=device
                )

                y = torch.as_tensor(
                    batch["label"].to_numpy(),
                    dtype=torch.long,
                    device=device
                )

                optimizer.zero_grad()

                # Replace this call with the complete
                # TabR retrieval-aware forward pass.
                #
                # The retrieval module must provide
                # embeddings, labels and similarity scores.

                # logits = model(x, retrieved, labels, scores)

                # Temporary baseline forward:
                # use a model variant with a simple
                # classification head for smoke testing.
                logits = model.module.predictor(
                    torch.cat(
                        [
                            model.module.encoder(x),
                            torch.zeros(
                                x.shape[0],
                                128 + args.num_classes,
                                device=device
                            )
                        ],
                        dim=1
                    )
                )

                loss = torch.nn.functional.cross_entropy(
                    logits, y
                )

                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                steps += 1

        # Aggregate metrics across workers
        metrics = torch.tensor(
            [total_loss, steps],
            dtype=torch.float64,
            device=device
        )

        dist.all_reduce(
            metrics,
            op=dist.ReduceOp.SUM
        )

        if rank == 0:
            print(
                f"Epoch {epoch + 1}: "
                f"Loss = {metrics[0].item() / metrics[1].item():.5f}"
            )

            torch.save(
                model.module.state_dict(),
                f"tabr_epoch_{epoch + 1}.pt"
            )

    dist.destroy_process_group()



