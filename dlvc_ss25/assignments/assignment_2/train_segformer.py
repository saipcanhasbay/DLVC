
import argparse
import os
import torch
import torchvision.transforms.v2 as v2
from pathlib import Path
import os

from dlvc.models.segformer import  SegFormer
from dlvc.models.segment_model import DeepSegmenter
from dlvc.dataset.cityscapes import CityscapesCustom
from dlvc.dataset.oxfordpets import OxfordPetsCustom
from dlvc.metrics import SegMetrics
from dlvc.trainer import ImgSemSegTrainer

from constants import OXFORD_PETS_DATASET_PATH
from constants import CITYSCAPES_DATASET_PATH


def train(args):

    train_transform = v2.Compose([v2.ToImage(), 
                            v2.ToDtype(torch.float32, scale=True),
                            v2.Resize(size=(64,64), interpolation=v2.InterpolationMode.NEAREST),
                            v2.Normalize(mean = [0.485, 0.456,0.406], std = [0.229, 0.224, 0.225])])

    train_transform2 = v2.Compose([v2.ToImage(), 
                            v2.ToDtype(torch.long, scale=False),
                            v2.Resize(size=(64,64), interpolation=v2.InterpolationMode.NEAREST)])#,
    
    val_transform = v2.Compose([v2.ToImage(), 
                            v2.ToDtype(torch.float32, scale=True),
                            v2.Resize(size=(64,64), interpolation=v2.InterpolationMode.NEAREST),
                            v2.Normalize(mean = [0.485, 0.456,0.406], std = [0.229, 0.224, 0.225])])
    val_transform2 = v2.Compose([v2.ToImage(), 
                            v2.ToDtype(torch.long, scale=False),
                            v2.Resize(size=(64,64), interpolation=v2.InterpolationMode.NEAREST)])

    if args.dataset == "oxford":
        train_data = OxfordPetsCustom(root=OXFORD_PETS_DATASET_PATH, 
                                split="trainval",
                                target_types='segmentation', 
                                transform=train_transform,
                                target_transform=train_transform2,
                                download=True)

        val_data = OxfordPetsCustom(root=OXFORD_PETS_DATASET_PATH, 
                                split="test",
                                target_types='segmentation', 
                                transform=val_transform,
                                target_transform=val_transform2,
                                download=True)
    if args.dataset == "city":
        train_data = CityscapesCustom(root=CITYSCAPES_DATASET_PATH, 
                                split="train",
                                mode="fine",
                                target_type='semantic', 
                                transform=train_transform,
                                target_transform=train_transform2)
        val_data = CityscapesCustom(root=CITYSCAPES_DATASET_PATH, 
                                split="val",
                                mode="fine",
                                target_type='semantic', 
                                transform=val_transform,
                                target_transform=val_transform2)


    model_name_postfix = f"_{args.dataset}"
    # if CUDA exist, set device to the requested GPU otherwise use CPU
    if torch.cuda.is_available():
        gpu_id = args.gpu_id
        if gpu_id < 0 or gpu_id >= torch.cuda.device_count():
            raise ValueError(f"Requested GPU ID {gpu_id} is not available. ")
        device = torch.device(f"cuda:{gpu_id}")
    else:
        device = torch.device("cpu")

    # initialize the model
    seg_former = SegFormer(num_classes=len(train_data.classes_seg))
    model = DeepSegmenter(seg_former).to(device)

    # Case: fine-tuning phase
    if args.dataset == 'oxford' and args.pretrained_encoder_path is not None:
        model_name_postfix += f"_finetuning"

        # load the encoder weights from a checkpoint
        loaded = torch.load(args.pretrained_encoder_path, map_location="cpu")

        # set strict=False such that `linear_pred` layers for 3-class output are
        # not overwritten
        model.net.encoder.load_state_dict(loaded, strict=False)

        # freeze all encoder parameters if necessary
        if args.freeze_encoder:
            model_name_postfix += f"_freeze_encoder"
            for p in model.net.encoder.parameters():
                p.requires_grad_(False)
    else:
        model_name_postfix += f"_from-scratch"


    # initialize optimizer with the unfrozen parameters    
    optimizer = torch.optim.AdamW(
        params=filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        amsgrad=True,
    )

    lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizer=optimizer, gamma=0.98
    )

    # initialize the loss function
    if args.dataset == "city":
        # ignore label value 255 when training with the Cityscapes datset
        loss_fn = torch.nn.CrossEntropyLoss(ignore_index=255)
    else:
        loss_fn = torch.nn.CrossEntropyLoss()
    
    train_metric = SegMetrics(classes=train_data.classes_seg)
    val_metric = SegMetrics(classes=val_data.classes_seg)
    val_frequency = 2

    model_save_dir = Path(f"{args.save_dir}/segformer_{model_name_postfix}")
    model_save_dir.mkdir(parents=True, exist_ok=True)

    trainer = ImgSemSegTrainer(model, 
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
                    val_frequency = val_frequency,
                    model_name_postfix=model_name_postfix)
    trainer.train()
    # see Reference implementation of ImgSemSegTrainer
    # just comment if not used
    trainer.dispose() 

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Training SegFormer")
    parser.add_argument(
        "-d", "--gpu_id", default="0", type=int, help="Index of which GPU to use"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["oxford", "city"],
        help="Which dataset to train on: 'oxford' or 'city'.",
        default="oxford",
    )
    parser.add_argument(
        "--pretrained_encoder_path",
        type=str,
        default=None,
        help="Load these weights into `model.encoder` for fine-tuning.",
    )
    parser.add_argument(
        "--freeze_encoder",
        action="store_true",
        help="Do not train encoder layers (i.e., only decoder is trained).",
    )
    parser.add_argument(
        "--num_epochs", type=int, default=31, help="Number of training epochs."
    )
    parser.add_argument(
        "--batch_size", type=int, default=64, help="Batch size."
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