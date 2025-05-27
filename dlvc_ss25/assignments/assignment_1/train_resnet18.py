## Feel free to change the imports according to your implementation and needs
import argparse
import os
import torch
import torchvision.transforms.v2 as v2
from pathlib import Path
import os

from assignment_1_code.models.class_model import (
    DeepClassifier,
)  # etc. change to your model
from assignment_1_code.metrics import Accuracy
from assignment_1_code.trainer import ImgClassificationTrainer
from assignment_1_code.datasets.cifar10 import CIFAR10Dataset
from assignment_1_code.datasets.dataset import Subset
from constants import *
from torchvision.models import resnet18
from assignment_1_code.models.cnn import SimpleCNN
from assignment_1_code.models.vit import VisionTransformer

"""
This is basically the same as `train.py`, but since the assignemnt necessitates
three seperate files, we provide them as such.
"""


def train(args):

    ### Implement this function so that it trains a specific model as described in the instruction.md file
    ## feel free to change the code snippets given here, they are just to give you an initial structure
    ## but do not have to be used if you want to do it differently
    ## For device handling you can take a look at pytorch documentation

    # initialize training and validations transforms
    if args.model == "resnet":
        train_transform = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                # data augmentation by a random crop to introduce translations
                v2.RandomCrop(
                    size=(CIFAR_IMAGE_SIZE, CIFAR_IMAGE_SIZE), padding=4
                ),
                # data augmentation by a horizontally flip
                v2.RandomHorizontalFlip(),
                # data augmentation by a gaussian blur
                # v2.RandomApply([v2.GaussianBlur(3)]),
                # data augmentation by random rotation
                # v2.RandomRotation(20),
                v2.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
    elif args.model == "cnn":
        train_transform = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                # data augmentation by a random crop to introduce translations
                v2.RandomCrop(
                    size=(CIFAR_IMAGE_SIZE, CIFAR_IMAGE_SIZE), padding=4
                ),
                # data augmentation by a horizontally flip
                v2.RandomHorizontalFlip(),
                # data augmentation by a gaussian blur
                # v2.RandomApply([v2.GaussianBlur(3)]),
                # data augmentation by random rotation
                # v2.RandomRotation(20),
                v2.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )
    elif args.model == "vit":
        train_transform = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                # data augmentation by a random crop to introduce translations
                v2.RandomCrop(
                    size=(CIFAR_IMAGE_SIZE, CIFAR_IMAGE_SIZE), padding=4
                ),
                # data augmentation by a horizontally flip
                v2.RandomHorizontalFlip(),
                # data augmentation by a gaussian blur
                # v2.RandomApply([v2.GaussianBlur(3)]),
                # data augmentation by random rotation
                # v2.RandomRotation(20),
                v2.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

    val_transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    # initialize training and validation datasets
    train_data = CIFAR10Dataset(
        fdir=CIFAR10_dataset_dir,
        subset=Subset.TRAINING,
        transform=train_transform,
    )
    val_data = CIFAR10Dataset(
        fdir=CIFAR10_dataset_dir,
        subset=Subset.VALIDATION,
        transform=val_transform,
    )

    # if CUDA exist, set device to the requested GPU otherwise use CPU
    if torch.cuda.is_available():
        gpu_id = args.gpu_id
        if gpu_id < 0 or gpu_id >= torch.cuda.device_count():
            raise ValueError(f"Requested GPU ID {gpu_id} is not available. ")
        device = torch.device(f"cuda:{gpu_id}")
    else:
        device = torch.device("cpu")

    n_classes = train_data.num_classes()
    if args.model == "resnet":

        # initialize resnet18 and wrap to model
        model_resnet = resnet18(num_classes=n_classes)

        # fully connected layer with a dropout-augmented version
        model_resnet.fc.register_forward_hook(
            lambda m, input, output: torch.nn.functional.dropout(
                output, p=args.dropout_rate, training=m.training
            )
        )

        model = DeepClassifier(net=model_resnet)

        # create a separate directory for saved models
        model_save_dir = Path("saved_models")
        model_save_dir.mkdir(exist_ok=True)
    elif args.model == "cnn":

        # initialize the custom CNN model
        model = SimpleCNN(
            "SimpleCNN",
            img_size=CIFAR_IMAGE_SIZE,
            n_classes=n_classes,
            dropout_rate=args.dropout_rate,
            batch_norm=True,
        )

        # create a separate directory for saved models
        model_save_dir = Path("cnn_saved_models")
        model_save_dir.mkdir(exist_ok=True)
    elif args.model == "vit":
        # set hyperparameters for the Vision Transformer
        patch_size = 2
        dim = 128  # embedding dimension
        depth = 4  # number of transformer blocks
        heads = 8  # number of attention heads
        mlp_ratio = 4
        qkv_bias = True

        # initialize the custom Vision Transformer model
        model = VisionTransformer(
            image_size=CIFAR_IMAGE_SIZE,
            patch_size=patch_size,
            num_classes=n_classes,
            dim=dim,
            depth=depth,
            heads=heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            dropout=args.dropout_rate,
        )

        # create a separate directory for saved models
        model_save_dir = Path("vit_saved_models")
        model_save_dir.mkdir(exist_ok=True)
    else:
        raise ValueError(
            f"Unexpected model {args.model}. Allowed: 'resnet', 'cnn', 'vit'."
        )

    model.to(device)

    # initialize the optimizer, loss function and learning rate scheduler
    optimizer = torch.optim.AdamW(
        params=model.parameters(),
        lr=args.lr,
        amsgrad=True,
        weight_decay=args.weight_decay,
    )
    loss_fn = torch.nn.CrossEntropyLoss()
    lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizer=optimizer, gamma=0.9
    )

    # initialize traning and validation accuracy metric
    train_metric = Accuracy(classes=train_data.classes)
    val_metric = Accuracy(classes=val_data.classes)
    val_frequency = 5

    trainer = ImgClassificationTrainer(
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
        batch_size=args.batch_size,
        val_frequency=val_frequency,
    )
    trainer.train()


if __name__ == "__main__":
    ## Feel free to change this part - you do not have to use this argparse and gpu handling
    args = argparse.ArgumentParser(description="Training")
    args.add_argument(
        "-d",
        "--gpu_id",
        default="0",
        type=int,
        help="index of which GPU to use",
    )

    if not isinstance(args, tuple):
        args = args.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    args.gpu_id = 0
    args.num_epochs = 30

    # indicate which model to use - available 'resnet', 'cnn', 'vit'
    args.model = "resnet"

    # optimizer learning rate
    args.lr = 0.003

    # number of samples in one batch
    args.batch_size = 128

    """
    Weight decay is a form of regularization often used to prevent overfitting
    by penalizing large weights in model's parameters.
    """
    args.weight_decay = 1e-5

    """
    Regularization to the network by randomly setting a fraction of the input
    units to 0 at each update during the training time. It helps to prevent
    units from co-adapting too much. Dropout rate is the probability of an
    element to be zeroed.
    """
    args.dropout_rate = 0.2

    train(args)
