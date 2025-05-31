import argparse
import os
import torch
import torchvision.transforms.v2 as v2
from pathlib import Path
from torchvision.models.segmentation import fcn_resnet50
from torchvision.models import ResNet50_Weights

from dlvc.models.segment_model import DeepSegmenter
from dlvc.dataset.oxfordpets import OxfordPetsCustom
from dlvc.metrics import SegMetrics
from dlvc.trainer import ImgSemSegTrainer

from constants import OXFORD_PETS_DATASET_PATH


def train(args):

    train_transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Resize(
                size=(64, 64), interpolation=v2.InterpolationMode.NEAREST
            ),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    train_transform2 = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.long, scale=False),
            v2.Resize(
                size=(64, 64), interpolation=v2.InterpolationMode.NEAREST
            ),
        ]
    )

    val_transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Resize(
                size=(64, 64), interpolation=v2.InterpolationMode.NEAREST
            ),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    val_transform2 = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.long, scale=False),
            v2.Resize(
                size=(64, 64), interpolation=v2.InterpolationMode.NEAREST
            ),
        ]
    )

    train_data = OxfordPetsCustom(
        root=OXFORD_PETS_DATASET_PATH,
        split="trainval",
        target_types="segmentation",
        transform=train_transform,
        target_transform=train_transform2,
        download=True,
    )

    val_data = OxfordPetsCustom(
        root=OXFORD_PETS_DATASET_PATH,
        split="test",
        target_types="segmentation",
        transform=val_transform,
        target_transform=val_transform2,
        download=True,
    )

    # if CUDA exist, set device to the requested GPU otherwise use CPU
    if torch.cuda.is_available():
        gpu_id = args.gpu_id
        if gpu_id < 0 or gpu_id >= torch.cuda.device_count():
            raise ValueError(f"Requested GPU ID {gpu_id} is not available. ")
        device = torch.device(f"cuda:{gpu_id}")
    else:
        device = torch.device("cpu")

    # choose a FCN variant
    model_name_postfix = ""
    if args.model == "fcn_scratch":
        fcn_net = fcn_resnet50(weights_backbone=None, num_classes=3)
        model_name_postfix = "-from-scratch"
    elif args.model == "fcn_pretrained":
        fcn_net = fcn_resnet50(
            weights_backbone=ResNet50_Weights.DEFAULT, num_classes=3
        )
        model_name_postfix = "pre-trained"
    else:
        raise ValueError(f"Unexpected model choice: {args.model}.")

    model = DeepSegmenter(fcn_net).to(device)

    # initialize hyperparameters
    optimizer = torch.optim.AdamW(
        params=model.parameters(),
        lr=args.lr,
        amsgrad=True,
    )
    loss_fn = torch.nn.CrossEntropyLoss()
    lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizer=optimizer, gamma=0.98
    )

    train_metric = SegMetrics(classes=train_data.classes_seg)
    val_metric = SegMetrics(classes=val_data.classes_seg)
    val_frequency = 2

    model_save_dir = Path(f"{args.save_dir}/{args.model}")
    model_save_dir.mkdir(parents=True, exist_ok=True)

    trainer = ImgSemSegTrainer(
        model,
        optimizer,
        loss_fn,
        lr_scheduler,
        train_metric,
        val_metric,
        train_data,
        val_data,
        device,
        args.num_epochs,
        model_save_dir,
        batch_size=64,
        val_frequency=val_frequency,
        model_name_postfix=model_name_postfix,
    )
    trainer.train()

    # see Reference implementation of ImgSemSegTrainer
    # just comment if not used
    trainer.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Training FCN on Oxford Pets")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["fcn_scratch", "fcn_pretrained"],
        help="Which FCN-ResNet50 variant to train: 'fcn_scratch' or 'fcn_pretrained'",
    )
    parser.add_argument(
        "--gpu_id",
        type=int,
        default=0,
        help="Index of which GPU to use (if CUDA is available).",
    )
    parser.add_argument(
        "--num_epochs", type=int, default=30, help="Number of training epochs."
    )
    parser.add_argument(
        "--lr", type=float, default=0.001, help="Learning rate for AdamW."
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="saved_models",
        help="Directory where checkpoints (best/last) are written.",
    )

    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)

    train(args)
