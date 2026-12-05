import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.247, 0.243, 0.261)


def build_model(num_classes=10):
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
    train = DataLoader(
        torchvision.datasets.CIFAR10(root="data", train=True, download=True, transform=tf),
        batch_size=args.batch, shuffle=True, num_workers=0,
    )
    test = DataLoader(
        torchvision.datasets.CIFAR10(root="data", train=False, download=True, transform=tf),
        batch_size=args.batch, shuffle=False, num_workers=0,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    lossfn = nn.CrossEntropyLoss()

    for ep in range(args.epochs):
        model.train()
        total = 0.0
        for x, y in train:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = lossfn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * x.size(0)
        model.eval()
        correct, n = 0, 0
        with torch.no_grad():
            for x, y in test:
                x, y = x.to(device), y.to(device)
                correct += (model(x).argmax(1) == y).sum().item()
                n += y.size(0)
        print(f"epoch {ep + 1}/{args.epochs}  loss {total / len(train.dataset):.4f}  acc {correct / n:.4f}")

    os.makedirs("weights", exist_ok=True)
    torch.save(model.state_dict(), "weights/model.pth")
    print("saved weights/model.pth")


if __name__ == "__main__":
    main()
