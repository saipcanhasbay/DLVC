import torch
import torch.nn as nn
from pathlib import Path


class DeepClassifier(nn.Module):
    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)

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

        torch.save(self.net.state_dict(), save_path)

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
        self.net.load_state_dict(state_dict)
