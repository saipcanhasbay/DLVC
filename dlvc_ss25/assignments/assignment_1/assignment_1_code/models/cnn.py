from pathlib import Path
import torch.nn as nn
import torch.nn.functional as F
import torch


class SimpleCNN(nn.Module):
    def __init__(
        self,
        name: str,
        img_size: int,
        n_classes: int,
        dropout_rate: float = 0.0,
        batch_norm: bool = True,
    ):
        """
        Initialize the simple CNN architecture.

        Args:
            name (str): Name of the model.
            img_size (int): Size of the input images.
            n_classes (int): Number of output classes.
            dropout_rate (float, optional): Dropout probability rate between 0 and 1. Defaults to 0.0.
            batch_norm (bool, optional): Determines if batch normalization should be applied. Defaults to True.
        """
        super().__init__()

        self.name = name
        self.batch_norm = batch_norm
        self.img_size = img_size
        self.n_classes = n_classes

        # define, a max pooling, 2x2, halves the input dimensions
        pool_dim = 2
        self.max_pooling_layer = nn.MaxPool2d(pool_dim)

        # initialize layer parameters
        in_channels = 3  # RGB channels of an image
        out_channels = 32  # number of features
        kernel_size = 3
        stride = 1
        padding = self.compute_required_padding(
            self.img_size, kernel_size, self.img_size, stride
        )

        # define the first convolutional layer
        self.conv1 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
        )

        """
        Define the first batch normalization, if toggled.
        It standardizes the activation of each input channel across the batch.
        Thus, it adjusts the activation of each layer, so they have zero mean
        and one standard deviation (similar how input data is normalized).
        Moreover, after the standardization, it applies two trainable params.,
        scale and shift factors. These are learned during training and allow
        the network to undo the normalization, if it's beneficial. They
        provide the network the flexibility to learn the optimal scale and
        mean of the activations for each layer
        """
        if self.batch_norm:
            self.batch_norm_layer_1 = nn.BatchNorm2d(out_channels)

        """
        Define the second convolutional layer.
        The input dimensions must match the output of the first layer. We double
        input channels for the desired number of features (out_channels).
        """
        in_channels = out_channels
        out_channels = in_channels * 2
        self.conv2 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
        )

        # define the second batch normalization
        if self.batch_norm:
            self.batch_norm_layer_2 = nn.BatchNorm2d(out_channels)

        """
        Define the third convolutional layer.
        The input dimensions must match the output of the second layer. We
        double input channels for the desired number of features (out_channels).
        """
        in_channels = out_channels
        out_channels = in_channels * 2
        self.conv3 = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
        )

        # define the third batch normalization
        if self.batch_norm:
            self.batch_norm_layer_3 = nn.BatchNorm2d(out_channels)

        """
        Evaluate the image size before the fully connected layers.
        Note that we have three max pools with dimension `pool_dim`.
        """
        n_pools = 3
        img_out_size = self.img_size // (pool_dim**n_pools)

        # compute flattened input dimension for the first fully connected layer
        in_features = out_channels * img_out_size * img_out_size
        out_features = 128

        # define the first fully connected layer
        self.fc1 = nn.Linear(in_features=in_features, out_features=out_features)

        # define the second fully connected layer
        in_features = out_features
        out_features = 64
        self.fc2 = nn.Linear(in_features=in_features, out_features=out_features)

        # define the final fully connected layer
        in_features = out_features
        out_features = self.n_classes
        self.fc3 = nn.Linear(in_features=in_features, out_features=out_features)

        """
        Define a dropout layer.
        Dropout introduces regularization to the network to prevent overfitting.
        By randomly setting a fraction of the input units to 0 at each update
        during the training time, it helps to prevent units from co-adapting.
        """
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError("Expected 4 dimensional input tensor.")

        batch_size, C, H, W = x.shape
        if C != 3:
            raise ValueError("Expected 3 channels (RGB) from the input tensor.")
        if H != W:
            raise ValueError(
                "Expected identical height and width from the input tensor."
            )
        if H != self.img_size:
            raise ValueError(
                "Input tensor does not match the expected image size."
            )

        """
        Perform convolution, optionally batch normalization, pooling and ReLU.
        The output shape of x is [batch_size, out_channels_1, H // pool_dim,
        W // pool_dim].
        """
        x = self.conv1(x)
        if self.batch_norm:
            x = self.batch_norm_layer_1(x)
        x = self.max_pooling_layer(F.relu(x))

        """
        Perform convolution, optionally batch normalization, pooling and ReLU.
        The output shape of x is [batch_size, out_channels_2, H // pool_dim^2,
        W // pool_dim^2].
        """
        x = self.conv2(x)
        if self.batch_norm:
            x = self.batch_norm_layer_2(x)
        x = self.max_pooling_layer(F.relu(x))

        """
        Perform convolution, optionally batch normalization, pooling and ReLU.
        The output shape of x is [batch_size, out_channels_3, H // pool_dim^3,
        W // pool_dim^3].
        """
        x = self.conv3(x)
        if self.batch_norm:
            x = self.batch_norm_layer_3(x)
        x = self.max_pooling_layer(F.relu(x))

        """
        Reshape `x` into before applying the fully connected layers, shape:
        [batch_size, out_channels_3 * H // pool_dim^2 * W // pool_dim^2]
        """
        x = torch.flatten(x, start_dim=1)

        # apply dropout and fully connected layers
        x = self.dropout(x)
        x = F.relu(self.fc1(x))  # shape: [batch_size, out_features]
        x = F.relu(self.fc2(x))  # shape: [batch_size, out_features_2]
        x = self.fc3(x)  # shape: [batch_size, n_classes]

        return x

    @staticmethod
    def compute_required_padding(
        in_size: int,
        kernel_size: int,
        out_size: int,
        stride: int = 1,
    ) -> int:
        """
        Computes required padding after given input image size, kernel size,
        output image size, and stride.

        The formula for computing output image size is defined as
        out_size = (in_size - filter_size + 2 * padding) / stride + 1.

        Solving for padding gives the implementation of the function.
        """
        return (out_size * stride + kernel_size - in_size - 1) // 2

    def save(self, save_dir: Path, suffix=None):
        """
        Saves the model, adds suffix to filename if given
        """
        # ensure given directory exist
        if not save_dir.exists():
            raise ValueError("Given path `save_dir` does not exist.")

        # create save path and add suffix if necessary
        if suffix:
            # ensure suffix is type string
            if not isinstance(suffix, str):
                raise ValueError("The type of `suffix` is not string.")
            save_path = save_dir.joinpath(f"model_{suffix}.pth")
        else:
            save_path = save_dir.joinpath("model.pth")

        torch.save(self.state_dict(), save_path)

    def load(self, path, device=None):
        """
        Loads model from path
        Does not work with transfer model
        """
        path = Path(path)
        # ensure given path exists
        if not path.exists():
            raise ValueError("Given path does not exist.")

        # load parameters and buffers from state_dict
        state_dict = torch.load(path, map_location=device)
        self.load_state_dict(state_dict)
