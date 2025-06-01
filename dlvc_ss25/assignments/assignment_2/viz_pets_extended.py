import argparse
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torchvision
import torchvision.transforms.v2 as v2
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from torchvision.models.segmentation import fcn_resnet50
from torchvision.models import ResNet50_Weights
from constants import OXFORD_PETS_DATASET_PATH
from train_segformer import OxfordPetsCustom, SegFormer, DeepSegmenter


def imshow_tensor(tensor: torch.Tensor, ax=None):
    img = tensor.detach().cpu().numpy()
    img = np.transpose(img, (1, 2, 0))  # HxWxC
    if ax is None:
        plt.imshow(img)
    else:
        ax.imshow(img)
    ax.axis("off")


def imshow_mask(mask: torch.Tensor, ax=None, cmap="gray"):
    """
    Given a tesnor in [H,W] shape with class-ids {0,1,2}, show it as a 2D image.
    """
    m = mask.detach().cpu().numpy()

    if m.ndim == 3:
        m = m.squeeze(0)

    if ax is None:
        plt.imshow(m, cmap=cmap, vmin=0, vmax=m.max())
        plt.axis("off")
    else:
        ax.imshow(m, cmap=cmap, vmin=0, vmax=m.max())
        ax.axis("off")


def plot_batch(images, masks, preds, model_path: Path):
    images_cpu = images.cpu()
    masks_cpu = masks.cpu()
    preds_cpu = preds.cpu()

    # iterate over batch and plot each triplet
    for idx in range(images_cpu.size(0)):
        fig, axs = plt.subplots(1, 3, figsize=(12, 4))

        # we normalized during val_transform, so unnormalize
        img = images_cpu[idx]
        inv_norm = torchvision.transforms.Normalize(
            mean=[
                -m / s
                for m, s in zip([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ],
            std=[1 / s for s in [0.229, 0.224, 0.225]],
        )
        img_disp = inv_norm(img)
        img_disp = torch.clamp(img_disp, 0.0, 1.0)
        imshow_tensor(img_disp, ax=axs[0])
        axs[0].set_title("Input Image")

        # ground‐truth mask
        imshow_mask(masks_cpu[idx], ax=axs[1])
        axs[1].set_title("Ground Truth Mask")

        # predicted mask
        imshow_mask(preds_cpu[idx], ax=axs[2])
        axs[2].set_title("Predicted Mask")

        # save one figure per sample
        out_dir = Path(f"img/part6/{model_path}_viz_outputs_pets")
        out_dir.mkdir(exist_ok=True, parents=True)
        fig_path = out_dir / f"pet_sample_{idx}.png"
        plt.tight_layout()
        plt.savefig(fig_path)
        print(f"Saved visualization to: {fig_path}")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize Predicted Masks (OxfordIIITPet)"
    )
    parser.add_argument(
        "-d",
        "--gpu_id",
        default="0",
        type=int,
        help="Index of which GPU to use",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path of the (best) model.",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        required=True,
        choices=["SegFormer", "FCN_Resnet50"],
        help="Which Model type to use: 'SegFormer' or 'FCN_Resnet50'.",
        default="oxford",
    )

    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    val_transform_img = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Resize(
                size=(64, 64), interpolation=v2.InterpolationMode.NEAREST
            ),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    val_transform_mask = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.long, scale=False),
            v2.Resize(
                size=(64, 64), interpolation=v2.InterpolationMode.NEAREST
            ),
        ]
    )

    val_dataset = OxfordPetsCustom(
        root=OXFORD_PETS_DATASET_PATH,
        split="test",
        target_types="segmentation",
        transform=val_transform_img,
        target_transform=val_transform_mask,
        download=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=4, shuffle=False, num_workers=2
    )

    # if CUDA exist, set device to the requested GPU otherwise use CPU
    if torch.cuda.is_available():
        gpu_id = args.gpu_id
        if gpu_id < 0 or gpu_id >= torch.cuda.device_count():
            raise ValueError(f"Requested GPU ID {gpu_id} is not available. ")
        device = torch.device(f"cuda:{gpu_id}")
    else:
        device = torch.device("cpu")

    # Load the provided model
    num_classes = len(val_dataset.classes_seg)
    if args.model_type == "SegFormer":
        segformer = SegFormer(num_classes=num_classes)
        model = DeepSegmenter(segformer).to(device)
        model_path = Path(args.model_path)
        state_dict = torch.load(model_path, map_location="cpu")
        model.net.load_state_dict(state_dict)
    elif args.model_type == "FCN_Resnet50":
        model = fcn_resnet50(
            weights_backbone=ResNet50_Weights.DEFAULT, num_classes=num_classes
        ).to(device)
        state_dict = torch.load(args.model_path, map_location="cpu")
        model.load_state_dict(state_dict)
    else:
        raise ValueError(
            "Unknown model type. Available: ['SegFormer', 'FCN_Resnet50']"
        )

    model.eval()

    # run evaluation on the first batch of val_loader and plot
    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)
            masks = masks.to(device)

            # predicted logits, where shape is [B, num_classes, H, W]
            logits = model(images)

            # convert to predicted class per pixel, where shape is [B, 64, 64]
            # For SegFormer+DeepSegmenter, `model(images)` is already a [B,C,H,W] tensor.
            # For FCN_ResNet50, `model(images)` returns a dict { "out": [B,C,H,W], … }.
            raw_out = model(images)
            if isinstance(raw_out, dict):
                logits = raw_out["out"]
            else:
                logits = raw_out
            preds = torch.argmax(logits, dim=1)

            plot_batch(images, masks, preds, args.model_path)

            # we only wanted the first batch - stop after one iteration
            break
