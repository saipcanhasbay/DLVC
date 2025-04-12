CIFAR10_dataset_dir = "cifar-10-batches-py"
CIFAR10_expected_training_filenames = [
    "data_batch_1",
    "data_batch_2",
    "data_batch_3",
    "data_batch_4",
]
CIFAR10_expected_validation_filenames = [
    "data_batch_5",
]
CIFAR10_expected_test_filenames = [
    "test_batch",
]
CIFAR10_expected_filesnames = (
    CIFAR10_expected_training_filenames
    + CIFAR10_expected_validation_filenames
    + CIFAR10_expected_test_filenames
)
CIFAR_IMAGE_SIZE = 32