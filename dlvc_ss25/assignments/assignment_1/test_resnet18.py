## Feel free to change the imports according to your implementation and needs
import argparse
import os
import torch
import torchvision.transforms.v2 as v2
import os

from torchvision.models import resnet18  # change to the model you want to test
from assignment_1_code.models.class_model import DeepClassifier
from assignment_1_code.metrics import Accuracy
from assignment_1_code.datasets.cifar10 import CIFAR10Dataset
from assignment_1_code.datasets.dataset import Subset
from constants import *
from tqdm import tqdm
from assignment_1_code.models.cnn import SimpleCNN
from assignment_1_code.models.vit import VisionTransformer

"""
This is basically the same as `test.py`, but since the assignemnt necessitates
three seperate files, we provide them as such.
"""


def test(args):

    # initialize test transforms
    transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    # if CUDA exist, set device to the requested GPU otherwise use CPU
    if torch.cuda.is_available():
        gpu_id = args.gpu_id
        if gpu_id < 0 or gpu_id >= torch.cuda.device_count():
            raise ValueError(f"Requested GPU ID {gpu_id} is not available. ")
        device = torch.device(f"cuda:{gpu_id}")
    else:
        device = torch.device("cpu")

    pin_memory = True if device.type == "cuda" else False

    # initialize test data
    test_data = CIFAR10Dataset(
        fdir=CIFAR10_dataset_dir,
        subset=Subset.TEST,
        transform=transform,
    )

    # initialize data loader for the test dataset
    test_data_loader = torch.utils.data.DataLoader(
        test_data,
        batch_size=128,
        shuffle=False,
        num_workers=1,
        pin_memory=pin_memory,
    )

    n_classes = test_data.num_classes()
    if args.model == "resnet":
        args.path_to_trained_model = "saved_models/model_best.pth"
        
        # initialize resnet18 and wrap to model
        model_resnet = resnet18(num_classes=n_classes)

        # fully connected layer with a dropout-augmented version
        model_resnet.fc.register_forward_hook(
            lambda m, input, output: torch.nn.functional.dropout(
                output, p=0.0, training=m.training
            )
        )
        
        model = DeepClassifier(model_resnet)
    elif args.model == "cnn":
        args.path_to_trained_model = "cnn_saved_models/model_best.pth"

        model = SimpleCNN(
            "SimpleCNN",
            img_size=CIFAR_IMAGE_SIZE,
            n_classes=n_classes,
            dropout_rate=0.0,
            batch_norm=True,
        )
    elif args.model == "vit":
        args.path_to_trained_model = "vit_saved_models/model_best.pth"

        # set hyperparameters for the Vision Transformer
        patch_size = 2
        dim = 128  # embedding dimension
        depth = 6  # number of transformer blocks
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
            dropout=0.0,
        )
    else:
        raise ValueError(
            f"Unexpected model {args.model}. Allowed: 'resnet', 'cnn'."
        )

    model.load(args.path_to_trained_model, device=device)
    model.to(device)

    # initialize loss function and test accuracy metric
    loss_fn = torch.nn.CrossEntropyLoss()
    test_metric = Accuracy(classes=test_data.classes)

    # set model to test /  evaluation mode
    model.eval()

    # reset test metric
    test_metric.reset()

    # initialize loss
    running_loss = 0.0
    n_batches = len(test_data_loader)

    # start with the test
    for batch_idx, batch in tqdm(
        enumerate(test_data_loader), total=n_batches, desc="test"
    ):
        with torch.no_grad():
            # get the inputs and targets
            inputs, targets = batch

            # ensure they are on the same device
            inputs = inputs.to(device)
            targets = targets.to(device)

            # forward pass to compute the predictions
            predictions = model(inputs)

            # evaluate the loss function
            loss = loss_fn(predictions, targets)

            # update accuracy metric
            test_metric.update(predictions.cpu(), targets.cpu())

            # accumulate running loss
            running_loss += loss.item()

    # average running loss
    running_loss /= n_batches

    # print info
    print(f"test loss: {running_loss}\n")
    print(test_metric)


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

    # indicate which model to use - available 'resnet', 'cnn', 'vit'
    args.model = "resnet"

    test(args)
