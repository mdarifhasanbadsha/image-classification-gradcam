# image-classification-gradcam

Image classification with **Grad-CAM explainability** — the same pipeline I applied to plant-disease detection. A pretrained ResNet18 is fine-tuned on CIFAR-10 (**79% test accuracy in 2 epochs on CPU**), then Grad-CAM heatmaps show exactly which pixels drive each prediction.

![Grad-CAM heatmaps](assets/gradcam.png)

*Left: original image. Right: Grad-CAM heatmap (red = high influence on the predicted class).*

## Train

```bash
pip install -r requirements.txt
python train.py --epochs 2
```

CIFAR-10 downloads automatically on first run; weights are saved to `weights/model.pth`. Trains on CPU out of the box (2 epochs ≈ a few minutes).

## Explain

```bash
python gradcam.py --weights weights/model.pth --count 8
```

Writes a grid of originals + heatmaps to `assets/gradcam.png`.

## Notes

- The model is the same ResNet18 + fine-tune + Grad-CAM pipeline I used for the potato leaf-disease classifier in my earlier paper — point `train.py` at a custom image folder to reproduce that on a different dataset.
- Grad-CAM is computed from the last layer of `layer4` with gradient-weighted class activation mapping.
