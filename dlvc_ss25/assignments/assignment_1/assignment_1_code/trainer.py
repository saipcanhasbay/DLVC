import torch
from typing import Tuple
from abc import ABCMeta, abstractmethod
from pathlib import Path
from tqdm import tqdm
from metrics import Accuracy
from datasets import cifar10
import warnings

# for wandb users:
from assignment_1_code.wandb_logger import WandBLogger


class BaseTrainer(metaclass=ABCMeta):
    """
    Base class of all Trainers.
    """

    @abstractmethod
    def train(self) -> None:
        """
        Holds training logic.
        """

        pass

    @abstractmethod
    def _val_epoch(self) -> Tuple[float, float, float]:
        """
        Holds validation logic for one epoch.
        """

        pass

    @abstractmethod
    def _train_epoch(self) -> Tuple[float, float, float]:
        """
        Holds training logic for one epoch.
        """

        pass


class ImgClassificationTrainer(BaseTrainer):
    """
    Class that stores the logic for training a model for image classification.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim,
        loss_fn: torch.nn,
        lr_scheduler: torch.optim.lr_scheduler,
        train_metric: Accuracy,
        val_metric: Accuracy,
        train_data: cifar10.CIFAR10Dataset,
        val_data: cifar10.CIFAR10Dataset,
        device: torch.device,
        num_epochs: int,
        training_save_dir: Path,
        batch_size: int = 4,
        val_frequency: int = 5,
    ) -> None:
        """
        Args and Kwargs:
            model (nn.Module): Deep Network to train
            optimizer (torch.optim): optimizer used to train the network
            loss_fn (torch.nn): loss function used to train the network
            lr_scheduler (torch.optim.lr_scheduler): learning rate scheduler used to train the network
            train_metric (dlvc.metrics.Accuracy): Accuracy class to get mAcc and mPCAcc of training set
            val_metric (dlvc.metrics.Accuracy): Accuracy class to get mAcc and mPCAcc of validation set
            train_data (dlvc.datasets.cifar10.CIFAR10Dataset): Train dataset
            val_data (dlvc.datasets.cifar10.CIFAR10Dataset): Validation dataset
            device (torch.device): cuda or cpu - device used to train the network
            num_epochs (int): number of epochs to train the network
            training_save_dir (Path): the path to the folder where the best model is stored
            batch_size (int): number of samples in one batch
            val_frequency (int): how often validation is conducted during training (if it is 5 then every 5th
                                epoch we evaluate model on validation set)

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

        # initialize data loaders for the training and validation datasets
        num_workers = 1
        pin_memory = True if self.device.type == "cuda" else False
        self.training_data_loader = torch.utils.data.DataLoader(
            train_data,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )
        self.validation_data_loader = torch.utils.data.DataLoader(
            val_data,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        )

        # initialize WandBLogger
        run_name = (
            self.model.net._get_name()
            if self.model.net
            else self.model.__class__.__name__
        )
        self.wandb_logger = WandBLogger(
            enabled=True, model=self.model, run_name=run_name
        )

    def dispose(self) -> None:
        self.wandb_logger.finish()

    def _train_epoch(self, epoch_idx: int) -> Tuple[float, float, float]:
        """
        Training logic for one epoch.
        Prints current metrics at end of epoch.
        Returns loss, mean accuracy and mean per class accuracy for this epoch.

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

            # zero the parameter gradients
            self.optimizer.zero_grad()

            # forward pass to compute the predictions
            predictions = self.model(inputs)

            # evaluate the loss function (i.e., how close we are to the targets)
            loss = self.loss_fn(predictions, targets)

            # compute the gradients
            loss.backward()

            # update the model parameters
            self.optimizer.step()

            # update accuracy metric
            self.train_metric.update(
                predictions.detach().cpu(), targets.detach().cpu()
            )

            # accumulate epoch loss
            epoch_loss += loss.item()

        # average epoch loss
        epoch_loss /= n_batches

        # compute mean and per class accuracy
        mean_accuracy = self.train_metric.accuracy()
        per_class_accuracy = self.train_metric.per_class_accuracy()

        # update the learning rate scheduler
        self.lr_scheduler.step()

        # print information
        print(f"______epoch {epoch_idx} (training)\n")
        print(self.train_metric)

        return epoch_loss, mean_accuracy, per_class_accuracy

    def _val_epoch(self, epoch_idx: int) -> Tuple[float, float, float]:
        """
        Validation logic for one epoch.
        Prints current metrics at end of epoch.
        Returns loss, mean accuracy and mean per class accuracy for this epoch on the validation data set.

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

                # forward pass to compute the predictions
                predictions = self.model(inputs)

                # evaluate the loss function (i.e., how close we are to the targets)
                loss = self.loss_fn(predictions, targets)

                # update accuracy metric
                self.val_metric.update(predictions.cpu(), targets.cpu())

                # accumulate epoch loss
                epoch_loss += loss.item()

        # average epoch loss
        epoch_loss /= n_batches

        # compute mean and per class accuracy
        mean_accuracy = self.val_metric.accuracy()
        mean_per_class_accuracy = self.val_metric.per_class_accuracy()

        # print information
        print(f"______epoch {epoch_idx} (validation)\n")
        print(self.val_metric)

        return epoch_loss, mean_accuracy, mean_per_class_accuracy

    def train(self) -> None:
        """
        Full training logic that loops over num_epochs and
        uses the _train_epoch and _val_epoch methods.
        Save the model if mean per class accuracy on validation data set is higher
        than currently saved best mean per class accuracy.
        Depending on the val_frequency parameter, validation is not performed every epoch.
        """

        # initialize the highest mean per class accuracy
        highest_mean_per_class_accuracy = 0.0

        # start the training and validation
        for epoch_idx in range(self.num_epochs):

            # perform training for one epoch
            (
                training_loss,
                training_mean_accuracy,
                training_mean_per_class_accuracy,
            ) = self._train_epoch(epoch_idx)

            # create log dictionary for WandB and add training metrics
            log_dict = {
                "epoch": epoch_idx,
                "training/loss": training_loss,
                "training/mean_accuracy": training_mean_accuracy,
                "training/mean_per_class_accuracy": training_mean_per_class_accuracy,
            }

            # perform validation for one epoch depending on the validation frequency
            if epoch_idx % self.val_frequency == 0:
                # perform validation for one epoch
                (
                    validation_loss,
                    validation_mean_accuracy,
                    validation_mean_per_class_accuracy,
                ) = self._val_epoch(epoch_idx)

                # update log dictionary with validation metrics
                log_dict.update(
                    {
                        "validation/loss": validation_loss,
                        "validation/mean_accuracy": validation_mean_accuracy,
                        "validation/mean_per_class_accuracy": validation_mean_per_class_accuracy,
                    }
                )

                # check if mean per class accuracy is better than before
                if (
                    validation_mean_per_class_accuracy
                    > highest_mean_per_class_accuracy
                ):
                    # print info
                    print(
                        f"\tHighest accuracy: {validation_mean_per_class_accuracy}"
                    )
                    print(
                        f"\tModel is saved to '{self.training_save_dir}'."
                    )

                    # update the highest mean per class accuracy
                    highest_mean_per_class_accuracy = (
                        validation_mean_per_class_accuracy
                    )

                    # save the model with the larger accuracy so far
                    self.model.save(self.training_save_dir, suffix="best")

            # save the last model
            if epoch_idx == self.num_epochs - 1:
                self.model.save(self.training_save_dir, suffix="last")

            # log the metrics using WandBLogger
            self.wandb_logger.log(log_dict)
