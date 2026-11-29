import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torch.nn import functional as F

from train_evaluate import CNNModel, RESULTS, ROOT, TEST_ROOT, preprocessing

OUTPUT = RESULTS / "xai"
CHECKPOINT = RESULTS / "vgg16_brain_mri_head.pt"
TARGET_LAYER = 29  # ReLU after the final convolution (conv5_3).
MIN_STABILIZER = 1e-9


def lrp(model, x, target):
    """Adapt the starter's gamma, epsilon and LRP-0 rules to the fitted model."""
    layers = list(model.features) + [model.avgpool, nn.Flatten(1)] + list(model.classifier)
    with torch.no_grad():
        activations = [x]
        for layer in layers:
            activations.append(layer(activations[-1]))
    logits = activations[-1]
    relevance = torch.zeros_like(logits)
    relevance[:, target] = logits[:, target]
    for index in reversed(range(len(layers))):
        layer = layers[index]
        if isinstance(layer, nn.Flatten):
            relevance = relevance.reshape_as(activations[index])
            continue
        if isinstance(layer, nn.AdaptiveAvgPool2d):
            if activations[index].shape != relevance.shape:
                raise ValueError("Expected the VGG16 7x7 pool to have identity geometry")
            continue
        if isinstance(layer, (nn.ReLU, nn.Dropout)):
            continue
        a = activations[index].detach().requires_grad_()
        if isinstance(layer, nn.MaxPool2d):
            z = F.avg_pool2d(a, layer.kernel_size, layer.stride, layer.padding)
        else:
            weight, bias = layer.weight.detach(), layer.bias.detach()
            if index <= 16:
                weight = weight + 0.25 * weight.clamp_min(0)
                bias = bias + 0.25 * bias.clamp_min(0)
            if isinstance(layer, nn.Conv2d):
                z = F.conv2d(a, weight, bias, layer.stride, layer.padding, layer.dilation, layer.groups)
            elif isinstance(layer, nn.Linear):
                z = F.linear(a, weight, bias)
            else:
                raise TypeError(type(layer))
        epsilon = MIN_STABILIZER
        if 17 <= index <= 30:
            epsilon = epsilon + 0.25 * z.detach().square().mean().sqrt()
        sign = torch.where(z.detach() >= 0, 1, -1)
        stabilized = z + sign * epsilon
        scale = relevance / stabilized.detach()
        gradient, = torch.autograd.grad(stabilized, a, scale)
        relevance = (a * gradient).detach()
    return relevance[0], logits


def grad_cam(model, x, target):
    with torch.no_grad():
        activation = model.features[:TARGET_LAYER + 1](x)
    activation.requires_grad_()
    features = model.features[TARGET_LAYER + 1:](activation)
    logits = model.classifier(torch.flatten(model.avgpool(features), 1))
    gradient, = torch.autograd.grad(logits[0, target], activation)
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    native = (weights * activation).sum(dim=1, keepdim=True).relu().detach()
    full = F.interpolate(native, size=x.shape[2:], mode="bilinear", align_corners=False)
    return full[0, 0], native[0, 0], logits.detach()


def overlay(base, values, limit, signed):
    normalized = np.clip(values / limit, -1 if signed else 0, 1)
    opacity = (0.72 * np.abs(normalized))[..., None]
    color = np.where(normalized[..., None] >= 0, [255, 77, 48], [55, 145, 255])
    return Image.fromarray((np.asarray(base) * (1 - opacity) + color * opacity).astype(np.uint8))


def figure(base, lrp_map, cam, lrp_limit, cam_limit, case, path):
    font_path = Path("C:/Windows/Fonts")
    title = ImageFont.truetype(str(font_path / "arialbd.ttf"), 23)
    body = ImageFont.truetype(str(font_path / "arial.ttf"), 16)
    image = Image.new("RGB", (1032, 472), "#f2f5f8")
    canvas = ImageDraw.Draw(image)
    canvas.text((18, 14), f'{case["id"]} | {case["image"]}', font=title, fill="#182438")
    canvas.text((18, 45), f'Dataset label: {case["dataset_label"]}    Prediction and target: {case["prediction"]}    Logit: {case["target_logit"]:.3f}', font=body, fill="#182438")
    for x, label, panel in zip((18, 356, 694), ("A. MRI input", "B. LRP", "C. Grad-CAM"), (
        base, overlay(base, lrp_map, lrp_limit, True), overlay(base, cam, cam_limit, False)
    )):
        canvas.text((x, 76), label, font=title, fill="#182438")
        image.paste(panel.resize((320, 320), Image.Resampling.BILINEAR), (x, 107))
    canvas.text((18, 437), "LRP: red positive, blue negative. Grad-CAM: red positive. Stronger colour indicates higher magnitude within each panel.", font=body, fill="#182438")
    image.save(path)


def describe(lrp_map, cam):
    def peak(arr):
        y, x = np.unravel_index(arr.argmax(), arr.shape)
        return [int(x), int(y)]

    def substantial(arr):
        return arr >= 0.5 * arr.max()

    a, b = substantial(lrp_map), substantial(cam)
    return {
        "pixel_coordinate_convention": "x from left and y from top in 224x224 inputs",
        "positive_lrp_peak_xy": peak(lrp_map),
        "grad_cam_peak_xy": peak(cam),
        "positive_lrp_half_max_pixels": int(a.sum()),
        "grad_cam_half_max_pixels": int(b.sum()),
        "positive_half_max_overlap_pixels": int((a & b).sum()),
        "positive_half_max_iou": float((a & b).sum() / (a | b).sum()),
    }


def main():
    OUTPUT.mkdir(exist_ok=True)
    with (RESULTS / "test_predictions.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    cases = []
    for predicted in ("meningioma_tumor", "no_tumor"):
        cases.append(next(row for row in rows if row["dataset_label"] == "meningioma_tumor"
                          and row["prediction"] == predicted and float(row[f"logit_{predicted}"]) > 0))
    torch.hub.set_dir(str(ROOT / ".cache" / "torch" / "hub"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    wrapped = CNNModel(len(checkpoint["class_to_idx"])).to(device=device, memory_format=torch.channels_last).eval()
    wrapped.vgg16.classifier[6].load_state_dict(checkpoint["classifier_head"])
    model = wrapped.vgg16.requires_grad_(False)
    records = []
    for number, row in enumerate(cases, 1):
        case_id = f"case_{number:02}"
        target = checkpoint["class_to_idx"][row["prediction"]]
        with Image.open(TEST_ROOT / row["image"]) as original:
            original = original.convert("RGB")
            x = preprocessing()(original).unsqueeze(0).to(device, memory_format=torch.channels_last)
            base = original.resize((224, 224), Image.Resampling.BILINEAR)
        channels, lrp_logits = lrp(model, x, target)
        cam, native, cam_logits = grad_cam(model, x, target)
        with torch.no_grad():
            logits = model(x)
        torch.testing.assert_close(lrp_logits, logits)
        torch.testing.assert_close(cam_logits, logits)
        np.testing.assert_allclose(
            logits[0].cpu().numpy(), [float(row[f"logit_{c}"]) for c in checkpoint["class_to_idx"]],
            atol=3e-3, rtol=1e-4
        )
        assert logits.argmax(1).item() == target
        lrp_map = channels.sum(0).cpu().numpy()
        cam_map = cam.cpu().numpy()
        assert np.isfinite(lrp_map).all() and np.isfinite(cam_map).all()
        assert lrp_map.max() > 0 and cam_map.max() > 0
        lrp_limit = float(np.quantile(np.abs(lrp_map[lrp_map != 0]), 0.99))
        cam_limit = float(cam_map.max())
        case = {
            "id": case_id, "image": row["image"],
            "dataset_label": row["dataset_label"], "prediction": row["prediction"],
            "target_class_index": target, "target_logit": logits[0, target].item(),
            "top_softmax_probability_uncalibrated": logits.softmax(1)[0, target].item(),
            "lrp_display_abs_p99": lrp_limit, "grad_cam_display_max": cam_limit,
            "lrp_raw_channel_total": float(channels.sum().item()),
            "lrp_raw_shape": list(channels.shape), "grad_cam_native_shape": list(native.shape),
            **describe(lrp_map, cam_map),
        }
        np.savez_compressed(OUTPUT / f"{case_id}_raw_maps.npz",
                            lrp_rgb=channels.cpu().numpy(), lrp_rgb_sum=lrp_map,
                            grad_cam_native=native.cpu().numpy(), grad_cam_upsampled=cam_map)
        figure(base, lrp_map, cam_map, lrp_limit, cam_limit, case, OUTPUT / f"{case_id}.png")
        records.append(case)
    (OUTPUT / "case_results.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()


