import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from PIL import Image

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.247, 0.243, 0.261)


def build_model(num_classes=10):
    m = torchvision.models.resnet18(weights=None)
    m.fc = torch.nn.Linear(m.fc.in_features, num_classes)
    return m


def jet(v):
    v = np.clip(v, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/model.pth")
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--out", default="assets")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()

    testset = torchvision.datasets.CIFAR10(root="data", train=False, download=True)
    tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    acts = {}
    grads = {}
    layer = model.layer4[-1]
    layer.register_forward_hook(lambda m, i, o: acts.__setitem__("v", o))
    layer.register_full_backward_hook(lambda m, gi, go: grads.__setitem__("v", go[0]))

    os.makedirs(args.out, exist_ok=True)
    cells = []
    for k in range(args.count):
        pil, true = testset[k]
        x = tf(pil).unsqueeze(0).to(device).requires_grad_(True)
        logits = model(x)
        cls = int(logits.argmax(1).item())
        model.zero_grad()
        logits[0, cls].backward()
        A = acts["v"][0]
        w = grads["v"][0].mean(dim=(1, 2))
        cam = F.relu((w.view(-1, 1, 1) * A).sum(0))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam = F.interpolate(cam[None, None], size=(32, 32), mode="bilinear")[0, 0].detach().cpu().numpy()
        base = np.array(pil.resize((32, 32)))
        heat = np.uint8(255 * jet(cam))
        over = np.uint8(0.55 * base + 0.45 * heat)
        cells.append((base, over, testset.classes[cls], testset.classes[true]))

    ncol = 4
    nrow = (len(cells) + ncol - 1) // ncol
    size, pad, gap = 32, 8, 4
    W = pad + ncol * (size * 2 + gap) + pad
    H = pad + nrow * (size + gap) + pad
    grid = np.full((H, W, 3), 255, np.uint8)
    for i, (base, over, pred, tru) in enumerate(cells):
        r, c = divmod(i, ncol)
        y = pad + r * (size + gap)
        x = pad + c * (size * 2 + gap)
        grid[y:y + size, x:x + size] = base
        grid[y:y + size, x + size + gap:x + size * 2 + gap] = over
    Image.fromarray(grid).save(f"{args.out}/gradcam.png")
    print("saved", f"{args.out}/gradcam.png")


if __name__ == "__main__":
    main()
