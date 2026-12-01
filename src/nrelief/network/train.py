import json
from pathlib import Path

import torch

from .net import Net


def make_dataset():
    # TODO: replace with real data
    x = torch.rand(1024, 2)
    y = torch.rand(1024, 3)
    return x, y


def export_weights(model: Net, out: Path):
    """Flatten each Linear as [weights (out x in, row-major), bias] into weights.bin."""
    chunks = []
    for tensor in model.state_dict().values():  # TODO: ensure order/layout matches the shader
        chunks.append(tensor.flatten().float())
    torch.cat(chunks).numpy().tofile(out / "weights.bin")
    (out / "meta.json").write_text(json.dumps({"sizes": list(model.sizes)}))


def train(out_dir="out/model", epochs=1, lr=1e-3):
    """Train the MLP, then write checkpoint.pt, weights.bin and meta.json to out_dir."""
    model = Net()
    x, y = make_dataset()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        # TODO: batching, loss, logging
        loss = torch.nn.functional.mse_loss(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"sizes": model.sizes, "state": model.state_dict()}, out / "checkpoint.pt")
    export_weights(model, out)
