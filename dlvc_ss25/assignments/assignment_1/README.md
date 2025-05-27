# Deep Learning for Visual Computing 2025S

Repository for the deep learning for visual computing [course](https://tiss.tuwien.ac.at/course/courseDetails.xhtml?dswid=3038&dsrid=115&semester=2025S&courseNr=183663).

## Virtual Environment Installation

We use [Conda](https://docs.conda.io/projects/conda/en/latest/index.html). Conda provides package, dependency, and environment management for any language.

We provide an [environment file](environment.yml) to create the conda virtual environment. Seperate installation of PyTorch is necessary (see also [PyTorch](#3-pytorch-installation)).

If you prefer, see also conda instructions provided by the course staff (e.g. [instructions.md](dlvc_ss25/assignments/assignment_0/instructions.md)).

### 1. Create Environment

```
conda env create -f environment.yml
```

### 2. Activate Environment

```
conda activate DLVC
```

### 3. PyTorch Installation

```
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

However, depending on your operating system it might differ. If you encounter any issues, see also [the PyTorch instructions](https://pytorch.org/).

## Assignment 1

As requested, you can find our [report](report.pdf) in the submitted zip directory. Similarly, `train_xxx.py` and `test_xxx.py` and all the necessary code can be found in the submitted zip directory.

Too much effort put onto this assignment; if you encounter any issues please contact the author `saipcanhasbay@gmail.com` or `e1428723@student.tuwien.ac.at`.

### Visual Studio Code

We used visual studio code for our implementation. You may add the following lines to your `launch.json` to run the `train_xxx.py` and `test_xxx.py` files - adjust the `cwd` accordingly:

```json
    "configurations": [
        {
            "name": "SS25 Assignment 1: train.py",
            "type": "debugpy",
            "request": "launch",
            "module": "train",
            "args": [],
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}/dlvc_ss25/assignments/assignment_1/"
        },     
        {
            "name": "SS25 Assignment 1: train_vit.py",
            "type": "debugpy",
            "request": "launch",
            "module": "train_vit",
            "args": [],
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}/dlvc_ss25/assignments/assignment_1/"
        },     
        {
            "name": "SS25 Assignment 1: test.py",
            "type": "debugpy",
            "request": "launch",
            "module": "test",
            "args": [],
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}/dlvc_ss25/assignments/assignment_1/"
        },     
        {
            "name": "SS25 Assignment 1: test_vit.py",
            "type": "debugpy",
            "request": "launch",
            "module": "test_vit",
            "args": [],
            "console": "integratedTerminal",
            "cwd": "${workspaceFolder}/dlvc_ss25/assignments/assignment_1/"
        },
```


