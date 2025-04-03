import pickle
from typing import Tuple
import numpy as np
import os
import logging
import torchvision.transforms.v2 as v2
from assignment_1_code.datasets.dataset import Subset, ClassificationDataset

# constants
cifar10_expected_training_filenames = [
    "data_batch_1",
    "data_batch_2",
    "data_batch_3",
    "data_batch_4",
]
cifar10_expected_validation_filenames = [
    "data_batch_5",
]
cifar10_expected_test_filenames = [
    "test_batch",
]
cifar10_expected_filesnames = (
    cifar10_expected_training_filenames
    + cifar10_expected_validation_filenames
    + cifar10_expected_test_filenames
)


class CIFAR10Dataset(ClassificationDataset):
    """
    Custom CIFAR-10 Dataset.
    """

    def __init__(
        self, fdir: str, subset: Subset, transform: v2.Transform | None = None
    ):
        """
        Initializes the CIFAR-10 dataset.
        """
        self.classes = (
            "plane",
            "car",
            "bird",
            "cat",
            "deer",
            "dog",
            "frog",
            "horse",
            "ship",
            "truck",
        )

        self.fdir = fdir
        self.subset = subset
        self.transform = transform

        self.check_valid_cifar10_dir(fdir)
        logging.info(f"`{fdir}` is a valid CIFAR10 directory.")

        self.images, self.labels = self.load_cifar()

    def load_cifar(self) -> Tuple:
        """
        Loads the dataset from a directory fdir that contains the Python version
        of the CIFAR-10, i.e. files "data_batch_1", "test_batch" and so on.
        Raises ValueError if fdir is not a directory or if a file inside it is missing.

        The subsets are defined as follows:
          - The training set contains all images from "data_batch_1" to "data_batch_4", in this order.
          - The validation set contains all images from "data_batch_5".
          - The test set contains all images from "test_batch".

        Depending on which subset is selected, the corresponding images and labels are returned.

        Images are loaded in the order they appear in the data files
        and returned as uint8 numpy arrays with shape (32, 32, 3), in RGB channel order.

        Returns:
            tuple[np.ndarray, np.ndarray]:
                - An np.uint8 typed array of images shaped as [N, 32, 32, 3].
                - An np.int64 typed array of labels shaped as [N].
        """

        def unpickle(file):
            with open(file, "rb") as fo:
                dict = pickle.load(fo, encoding="bytes")
            return dict

        # define filenames according to the specified subset
        if self.subset == Subset.TRAINING:
            filenames = cifar10_expected_training_filenames
        elif self.subset == Subset.VALIDATION:
            filenames = cifar10_expected_validation_filenames
        elif self.subset == Subset.TEST:
            filenames = cifar10_expected_test_filenames
        else:
            raise ValueError(f"Unexpected subset `{self.subset}`.")

        # load images and labels from the defined filenames
        images_list = []
        labels_list = []
        for filename in filenames:
            path = os.path.join(self.fdir, filename)
            data_dict = unpickle(path)

            images = data_dict[b"data"]  # shape: [N, 3072]
            images_list.append(images)

            labels = data_dict[b"labels"]
            labels_list.extend(labels)

        # reshape loaded images to obtain images of shape [N, 32, 32, 3]
        images = np.concatenate(images_list)
        images = images.reshape(-1, 3, 32, 32)  # shape: [N, 3, 32, 32]
        images = images.transpose((0, 2, 3, 1))  # shape: [N, 32, 32, 3]
        images = images.astype(np.uint8)  # ensure [0, 255) range

        return images, np.array(labels_list, dtype=np.int64)

    def __len__(self) -> int:
        """
        Returns the number of samples in the dataset.
        """
        return self.images.shape[0]

    def __getitem__(self, idx: int) -> Tuple:
        """
        Returns the idx-th sample in the dataset, which is a tuple,
        consisting of the image and labels.
        Applies transforms if not None.
        Raises IndexError if the index is out of bounds.
        """
        N = self.images.shape[0]
        if idx < 0 or idx >= N:
            raise IndexError(f"Index `{idx}` is out of bounds.")

        sample = self.images[idx]
        if self.transform is not None:
            sample = self.transform(sample)

        return [sample, self.labels[idx]]

    def num_classes(self) -> int:
        """
        Returns the number of classes.
        """
        return len(self.classes)

    def check_valid_cifar10_dir(self, fdir: str):
        """
        Checks if the provided path string is a valid CIFAR10 directory.

        Args:
            fdir (str): Directory path to check.

        Raises:
            ValueError: If `fdir` is not a valid directory or does not contain expected CIFAR10 files.
        """
        if not os.path.isdir(fdir):
            raise ValueError(
                f"Provided directory `{fdir}` is not a valid directory."
            )

        # check if the directory contains all the required files
        for filename in cifar10_expected_filesnames:
            filename = os.path.join(fdir, filename)
            if not os.path.isfile(filename):
                raise ValueError(
                    f"`{filename}` is not an expected CIFAR10 filename."
                )
