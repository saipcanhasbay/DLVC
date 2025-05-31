import collections
import torch
import warnings
from typing import Tuple
from abc import ABCMeta, abstractmethod
from pathlib import Path
from tqdm import tqdm
from dlvc.metrics import SegMetrics
from torchvision.datasets import VisionDataset
from dlvc.dataset.oxfordpets import OxfordPetsCustom

from dlvc.wandb_logger import WandBLogger


class BaseTrainer(metaclass=ABCMeta):
    """
    Base class of all Trainers.
    """

    @abstractmethod
    def train(self) -> None:
        """
        Returns the number of samples in the dataset.
        """

        pass

    @abstractmethod
    def _val_epoch(self) -> Tuple[float, float]:
        """
        Returns the number of samples in the dataset.
        """

        pass

    @abstractmethod
    def _train_epoch(self) -> Tuple[float, float]:
        """
        Returns the number of samples in the dataset.
        """

        pass


class ImgSemSegTrainer(BaseTrainer):
    """
    Class that stores the logic for training a model for image classification.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim,
        loss_fn: torch.nn,
        lr_scheduler: torch.optim.lr_scheduler,
        train_metric: SegMetrics,
        val_metric: SegMetrics,
        train_data: VisionDataset,
        val_data: VisionDataset,
        device: torch.device,
        num_epochs: int,
        training_save_dir: Path,
        batch_size: int = 4,
        val_frequency: int = 5,
        model_name_postfix: str = ""
    ):
        """
        Args and Kwargs:
            model (nn.Module): Deep Network to train
            optimizer (torch.optim): optimizer used to train the network
            loss_fn (torch.nn): loss function used to train the network
            lr_scheduler (torch.optim.lr_scheduler): learning rate scheduler used to train the network
            train_metric (dlvc.metrics.SegMetrics): SegMetrics class to get mIoU of training set
            val_metric (dlvc.metrics.SegMetrics): SegMetrics class to get mIoU of validation set
            train_data (dlvc.datasets...): Train dataset
            val_data (dlvc.datasets...): Validation dataset
            device (torch.device): cuda or cpu - device used to train the network
            num_epochs (int): number of epochs to train the network
            training_save_dir (Path): the path to the folder where the best model is stored
            batch_size (int): number of samples in one batch
            val_frequency (int): how often validation is conducted during training (if it is 5 then every 5th
                                epoch we evaluate model on validation set)
            model_name_postfix (str): Posfix for the WanDB model run_name

        What does it do:
            - Stores given variables as instance variables for use in other class methods e.g. self.model = model.
            - Creates data loaders for the train and validation datasets
            - Optionally use weights & biases for tracking metrics and loss: initializer W&B logger

        """

        # ensure the training directory exist
        if not training_save_dir.exists():
            warnings.warn(
                f"Provided training directory does not exist. Creating: '{training_save_dir.__str__()}'."
            )
            training_save_dir.mkdir()

        # store provided variables
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.lr_scheduler = lr_scheduler
        self.train_metric = train_metric
        self.val_metric = val_metric
        self.device = device
        self.num_epochs = num_epochs
        self.training_save_dir = training_save_dir
        self.val_frequency = val_frequency
        self.subtract_one = isinstance(train_data, OxfordPetsCustom)
        self.n_training_data = len(train_data)
        self.n_validation_data = len(val_data)

        # initialize data loaders for the training and validation datasets
        pin_memory = True if self.device.type == "cuda" else False
        self.training_data_loader = torch.utils.data.DataLoader(
            train_data,
            batch_size=batch_size,
            shuffle=True,
            num_workers=2,
            pin_memory=pin_memory,
        )
        self.validation_data_loader = torch.utils.data.DataLoader(
            val_data,
            batch_size=batch_size,
            shuffle=False,
            num_workers=1,
            pin_memory=pin_memory,
        )

        # initialize WandBLogger
        run_name = self.model.net._get_name() + model_name_postfix
        self.wandb_logger = WandBLogger(
            enabled=True, model=self.model, run_name=run_name
        )

    def dispose(self) -> None:
        self.wandb_logger.finish()

    def _train_epoch(self, epoch_idx: int) -> Tuple[float, float]:
        """
        Training logic for one epoch.
        Prints current metrics at end of epoch.
        Returns loss, mean IoU for this epoch.

        epoch_idx (int): Current epoch number
        """

        # set model to training mode
        self.model.train()

        # reset training metric
        self.train_metric.reset()

        # initialize epoch loss
        epoch_loss = 0.0
        n_batches = len(self.training_data_loader)

        # start training for one epoch
        for batch_idx, batch in tqdm(
            enumerate(self.training_data_loader),
            total=n_batches,
            desc="training",
        ):
            # get the inputs and targets
            inputs, targets = batch

            # ensure they are on the same device
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            # subtract one if necessary
            targets = targets.squeeze(1) - int(self.subtract_one)

            # zero the parameter gradients
            self.optimizer.zero_grad()

            # forward pass to compute the predictions
            predictions = self.model(inputs)
            if isinstance(predictions, collections.OrderedDict):
                predictions = predictions["out"]

            # evalute the loss function (i.e., how close we are to the targets)
            loss = self.loss_fn(predictions, targets)

            # compute the gradients
            loss.backward()

            # update the model parameters
            self.optimizer.step()

            # update the accuracy metric
            self.train_metric.update(
                predictions.detach().cpu(), targets.detach().cpu()
            )

            # accumulate epoch loss
            batch_size = inputs.shape[0]
            epoch_loss += loss.item() * batch_size

        # average epoch loss
        epoch_loss /= self.n_training_data

        # compute mean intersection over union (mIoU)
        mIoU = self.train_metric.mIoU()

        # update the learning rate scheduler
        self.lr_scheduler.step()

        # print information
        print(f"______epoch {epoch_idx} (training)\n")
        print(f"Loss: {epoch_loss}")
        print(self.train_metric)

        return epoch_loss, mIoU

    def _val_epoch(self, epoch_idx: int) -> Tuple[float, float]:
        """
        Validation logic for one epoch.
        Prints current metrics at end of epoch.
        Returns loss, mean IoU for this epoch on the validation data set.

        epoch_idx (int): Current epoch number
        """
        # set model to validation / evaluation mode
        self.model.eval()

        # reset validation metric
        self.val_metric.reset()

        # initialize epoch loss
        epoch_loss = 0.0
        n_batches = len(self.validation_data_loader)

        # start validation for one epoch
        for batch_idx, batch in tqdm(
            enumerate(self.validation_data_loader),
            total=n_batches,
            desc="validation",
        ):
            with torch.no_grad():
                # get the inputs and targets
                inputs, targets = batch

                # ensure they are on the same device
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                # subtract one if necessary
                targets = targets.squeeze(1) - int(self.subtract_one)

                # forward pass to compute the predictions
                predictions = self.model(inputs)
                if isinstance(predictions, collections.OrderedDict):
                    predictions = predictions["out"]

                # evaluate the loss function (i.e., how close we are to the targets)
                loss = self.loss_fn(predictions, targets)

                # update accuracy metric
                self.val_metric.update(predictions.cpu(), targets.cpu())

                # accumulate epoch loss
                batch_size = inputs.shape[0]
                epoch_loss += loss.item() * batch_size

        # average epoch loss
        epoch_loss /= self.n_validation_data

        # compute mean intersection over union (mIoU)
        mIoU = self.val_metric.mIoU()

        print(f"______epoch {epoch_idx} (validation)\n")
        print(f"Loss: {epoch_loss}")
        print(self.val_metric)

        return epoch_loss, mIoU

    def train(self) -> None:
        """
        Full training logic that loops over num_epochs and
        uses the _train_epoch and _val_epoch methods.
        Save the model if mean IoU on validation data set is higher
        than currently saved best mean IoU or if it is end of training.
        Depending on the val_frequency parameter, validation is not performed every epoch.
        """

        # initialize the highest mean intersection over union (mIoU) value
        highest_mIoU = 0.0

        # start the training and validation
        for epoch_idx in range(self.num_epochs):

            # perform training for one peoch
            (training_loss, training_mIoU) = self._train_epoch(epoch_idx)

            # create log dictionary for WandB and add training metrics
            log_dict = {
                "epoch": epoch_idx,
                "training/loss": training_loss,
                "training/mIoU": training_mIoU,
            }

            # perform validation for one epoch depending on the validation frequency
            if epoch_idx % self.val_frequency == 0:
                # perform validation for one epoch
                (
                    validation_loss,
                    validation_mIoU,
                ) = self._val_epoch(epoch_idx)

                # update log dictionary with validation metrics
                log_dict.update(
                    {
                        "validation/loss": validation_loss,
                        "validation/mIoU": validation_mIoU,
                    }
                )

                # check if mIoU is better than before
                if validation_mIoU > highest_mIoU:
                    # print info
                    print(f"\tHighest mIoU: {validation_mIoU}")
                    print(f"\tModel is saved to '{self.training_save_dir}'.")

                    # update the highest mIoU
                    highest_mIoU = validation_mIoU

                    # save the model with the larger accuracy so far
                    self.model.save(self.training_save_dir, suffix="best")

            # save the last model
            if epoch_idx == self.num_epochs - 1:
                self.model.save(self.training_save_dir, suffix="last")

            # log the metrics using WandBLogger
            self.wandb_logger.log(log_dict)
