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

---

If you encounter any issues, then follow the instructions given by the course staff (e.g. [instructions.md](dlvc_ss25/assignments/assignment_0/instructions.md)).
