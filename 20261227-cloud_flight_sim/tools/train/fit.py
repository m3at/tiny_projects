# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch"]
# ///
"""Fits the scattering network to data/scattering.f32 and writes src/model/weights.json."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
FEATURES = 24


def whole(numbers: torch.Tensor, unit: float) -> torch.Tensor:
    """Rounds to multiples of a unit, as src/model/network.ts reads them, but lets gradients pass."""
    return numbers + ((numbers / unit).round() * unit - numbers).detach()


class Scattering(torch.nn.Module):
    """Must match networkWgsl: squared-ReLU hidden layers and squared outputs."""

    def __init__(self, mean: torch.Tensor, scale: torch.Tensor, hidden: int):
        super().__init__()
        self.register_buffer("scale", whole(scale, 1 / 4))
        self.register_buffer("centre", mean * self.scale)
        self.rounded = False
        sizes = [FEATURES, hidden, hidden, 2]
        self.layers = torch.nn.ModuleList(
            torch.nn.Linear(a, b) for a, b in zip(sizes, sizes[1:])
        )
        torch.nn.init.constant_(self.layers[-1].bias, 0.4)

    def parts(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Weights and biases. That of the first layer centres the inputs, too, which helps the training."""
        parts = []
        for i, layer in enumerate(self.layers):
            weight, bias = layer.weight, layer.bias
            if self.rounded:
                weight = whole(weight, 1 / 64)
            if i == 0:
                bias = bias - weight @ self.centre
            parts.append((weight, whole(bias, 1 / 64) if self.rounded else bias))
        return parts

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.scale
        *hidden, (weight, bias) = self.parts()
        for w, b in hidden:
            x = torch.relu(x @ w.T + b).square()
        return (x @ weight.T + bias).square()


def loss_terms(predicted: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Relative error, so shaded regions count as much as sunlit ones. Dividing by the prediction
    # rather than the noisy target keeps the fit unbiased.
    sun = ((predicted[:, 0] - target[:, 0]) / (predicted[:, 0].detach() + 0.02)).square().mean()
    sky = (predicted[:, 1] - target[:, 1]).square().mean()
    return sun, sky


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=40_000)
    parser.add_argument("--hidden", type=int, default=12)
    parser.add_argument("--out", type=Path, default=ROOT / "src/model/weights.json")
    args = parser.parse_args()

    torch.manual_seed(0)
    torch.set_num_threads(2)
    rows = np.fromfile(ROOT / "data/scattering.f32", dtype=np.float32).reshape(-1, FEATURES + 3)
    rows = rows[np.isfinite(rows).all(axis=1)]
    scene = rows[:, -1]
    held_out = scene % 10 == 9
    train = torch.from_numpy(rows[~held_out])
    test = torch.from_numpy(rows[held_out])
    x, y = train[:, :FEATURES], train[:, FEATURES : FEATURES + 2]
    test_x, test_y = test[:, :FEATURES], test[:, FEATURES : FEATURES + 2]

    model = Scattering(x.mean(0), 1 / (x.std(0) + 1e-4), args.hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=4e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 8e-3, total_steps=args.steps)
    for step in range(args.steps):
        model.rounded = step > 0.3 * args.steps
        batch = torch.randint(len(x), (4096,))
        sun, sky = loss_terms(model(x[batch]), y[batch])
        optimizer.zero_grad()
        (sun + 4 * sky).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % 10_000 == 0:
            print(f"step {step}: sun {sun.item():.4f}, sky {sky.item():.5f}")

    with torch.no_grad():
        predicted = model(test_x)
    for i, name in enumerate(["sun", "sky"]):
        p, t = predicted[:, i], test_y[:, i]
        correlation = torch.corrcoef(torch.stack([p, t]))[0, 1]
        rmse = (p - t).square().mean().sqrt()
        print(f"held out {name}: r {correlation:.3f}, rmse {rmse:.4f}, energy {p.mean() / t.mean():.3f}")

    def counted(numbers: torch.Tensor, unit: float) -> list:
        return (numbers / unit).round().int().tolist()

    weights = {
        "scale": counted(model.scale, 1 / 4),
        "layers": [
            {"weights": counted(w, 1 / 64), "bias": counted(b, 1 / 64)} for w, b in model.parts()
        ],
    }
    args.out.write_text(json.dumps(weights) + "\n")
    print(f"{sum(p.numel() for p in model.parameters())} parameters written")


if __name__ == "__main__":
    main()
