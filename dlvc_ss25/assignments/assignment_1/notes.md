# Notes

## Test results

| Test Measure       | Resnet* | CNN*   | ViT*   | Resnet | CNN    | ViT    |
| ------------------ | ------- | ------ | ------ | ------ | ------ | ------ |
| Accuracy           | 0.8306  | 0.8222 | 0.7779 | 0.8187 | 0.8068 | 0.7645 |
| Per-Class Accuracy | 0.8306  | 0.8222 | 0.7779 | 0.8187 | 0.8068 | 0.7645 |
| Loss               | 0.5368  | 0.5239 | 0.6619 | 0.5646 | 0.5567 | 0.6812 |

## Part 6

### VIT

patch_size = 4
dim = 128  # embedding dimension
depth = 6  # number of transformer blocks
heads = 8  # number of attention heads
mlp_ratio = 4
qkv_bias = True
learning rate: 0.001
learning rate scheduler: ExponentialLR(gamma=0.9)
batch size: 128
weight decay: 0
dropout rate: 0.0
transforms: random crop, horizontal flip

The training and validations results can be found:
- [wandb training/validation plots](https://wandb.ai/saipcanhasbay-tu-wien/hasbay-DLVC-A1-project/runs/yvgjeggp)
- [wandb log file](dlvc_ss25\assignments\assignment_1\wandb\run-20250412_180030-yvgjeggp\files\output.log)


The test results are:

- Date: 14.04.2025
- Time: 11:13

```
test loss: 0.6619589494753487

accuracy: 0.7779
per class accuracy: 0.7779
Accuracy for class: plane is 0.78
Accuracy for class: car   is 0.85
Accuracy for class: bird  is 0.68
Accuracy for class: cat   is 0.66
Accuracy for class: deer  is 0.74
Accuracy for class: dog   is 0.70
Accuracy for class: frog  is 0.85
Accuracy for class: horse is 0.77
Accuracy for class: ship  is 0.89
Accuracy for class: truck is 0.85
```

### VIT

patch_size = 4
dim = 128  # embedding dimension
depth = 6  # number of transformer blocks
heads = 8  # number of attention heads
mlp_ratio = 4
qkv_bias = True
learning rate: 0.001
learning rate scheduler: ExponentialLR(gamma=0.9)
batch size: 128
weight decay: 1e-5
dropout rate: 0.2
transforms: random crop, horizontal flip

The training and validations results can be found:
- [wandb training/validation plots](https://wandb.ai/saipcanhasbay-tu-wien/hasbay-DLVC-A1-project/runs/yvgjeggp)
- [wandb log file](dlvc_ss25\assignments\assignment_1\wandb\run-20250412_180030-yvgjeggp\files\output.log)


The test results are:

- Date: 14.04.2025
- Time: 11:44

```
test loss: 0.6812175402912912

accuracy: 0.7645
per class accuracy: 0.7645
Accuracy for class: plane is 0.80
Accuracy for class: car   is 0.85
Accuracy for class: bird  is 0.69
Accuracy for class: cat   is 0.51
Accuracy for class: deer  is 0.71
Accuracy for class: dog   is 0.73
Accuracy for class: frog  is 0.84
Accuracy for class: horse is 0.80
Accuracy for class: ship  is 0.86
Accuracy for class: truck is 0.86
```

### CNN

#### SimpleCNN 3 Conv, 3 FC, 3 BN, 3 MP, 1DO ("Best CNN")

learning rate: 0.003
learning rate scheduler: ExponentialLR(gamma=0.9)
batch size: 128
weight decay: 1e-4
dropout rate: 0.2
transforms: random crop, horizontal flip

The training and validations results can be found:
- [wandb training/validation plots](https://wandb.ai/saipcanhasbay-tu-wien/hasbay-DLVC-A1-project/runs/6ajrvz0i)
- [wandb log file](dlvc_ss25\assignments\assignment_1\wandb\run-20250411_194104-6ajrvz0i\files\output.log)


The test results are:

- Date: 11.04.2025
- Time: 19:50

```
test loss: 0.5239778983442089

accuracy: 0.8222
per class accuracy: 0.8222
Accuracy for class: plane is 0.88
Accuracy for class: car   is 0.92
Accuracy for class: bird  is 0.70
Accuracy for class: cat   is 0.63
Accuracy for class: deer  is 0.81
Accuracy for class: dog   is 0.75
Accuracy for class: frog  is 0.87
Accuracy for class: horse is 0.86
Accuracy for class: ship  is 0.90
Accuracy for class: truck is 0.89
```

#### SimpleCNN 3 Conv, 3 FC, 3 BN, 3 MP, 1DO

learning rate: 0.003
learning rate scheduler: ExponentialLR(gamma=0.9)
batch size: 128
weight decay: 1e-4
dropout rate: 0.5

The training and validations results can be found:
- [wandb training/validation plots](https://wandb.ai/saipcanhasbay-tu-wien/hasbay-DLVC-A1-project/runs/dcssfk7u)
- [wandb log file](dlvc_ss25\assignments\assignment_1\wandb\run-20250411_184601-dcssfk7u\files\output.log)


The test results are:

- Date: 11.04.2025
- Time: 18:56

```
test loss: 0.5567873274978203

accuracy: 0.8068
per class accuracy: 0.8068
Accuracy for class: plane is 0.83
Accuracy for class: car   is 0.91
Accuracy for class: bird  is 0.70
Accuracy for class: cat   is 0.63
Accuracy for class: deer  is 0.78
Accuracy for class: dog   is 0.70
Accuracy for class: frog  is 0.86
Accuracy for class: horse is 0.86
Accuracy for class: ship  is 0.91
Accuracy for class: truck is 0.89
```

#### SimpleCNN 2 Conv, 2 FC, 2 BN, 2 MP, 1DO

learning rate: 0.001
learning rate scheduler: ExponentialLR(gamma=0.9)
batch size: 128
weight decay: 1e-4
dropout rate: 0.5

The training and validations results can be found:
- [wandb training/validation plots](https://wandb.ai/saipcanhasbay-tu-wien/hasbay-DLVC-A1-project/runs/yxlr4fe9)
- [wandb log file](dlvc_ss25\assignments\assignment_1\wandb\run-20250411_151242-yxlr4fe9\files\output.log)


The test results are:

- Date: 11.04.2025
- Time: 15:11

```
test loss: 0.7121461954297899

accuracy: 0.7495
per class accuracy: 0.7495
Accuracy for class: plane is 0.79
Accuracy for class: car   is 0.85
Accuracy for class: bird  is 0.61
Accuracy for class: cat   is 0.54
Accuracy for class: deer  is 0.67
Accuracy for class: dog   is 0.71
Accuracy for class: frog  is 0.81
Accuracy for class: horse is 0.80
Accuracy for class: ship  is 0.86
Accuracy for class: truck is 0.86
```

---

#### SimpleCNN 2 Conv, 2 FC, 2 BN, 2 MP, 1DO

learning rate: 0.003
learning rate scheduler: ExponentialLR(gamma=0.9)
batch size: 128
weight decay: 1e-4
dropout rate: 0.0

The training and validations results can be found:
- [wandb training/validation plots](https://wandb.ai/saipcanhasbay-tu-wien/hasbay-DLVC-A1-project/runs/h6hwucrx)
- [wandb log file](dlvc_ss25\assignments\assignment_1\wandb\run-20250411_145304-h6hwucrx\files\output.log)


The test results are:

- Date: 11.04.2025
- Time: 15:11

```
test loss: 0.7653248936315126

accuracy: 0.7352
per class accuracy: 0.7352
Accuracy for class: plane is 0.74
Accuracy for class: car   is 0.88
Accuracy for class: bird  is 0.60
Accuracy for class: cat   is 0.49
Accuracy for class: deer  is 0.70
Accuracy for class: dog   is 0.65
Accuracy for class: frog  is 0.80
Accuracy for class: horse is 0.81
Accuracy for class: ship  is 0.81
Accuracy for class: truck is 0.87
```

---

## Part 5

---

### Implementation: Vanilla + Data Augmentation (random crop, horizontal flip) + R

learning rate: 0.003
learning rate scheduler: ExponentialLR(gamma=0.9)
batch size: 128
weight decay: 1e-4
dropout rate: 0.0

The training and validations results can be found:
- [wandb training/validation plots](https://wandb.ai/saipcanhasbay-tu-wien/hasbay-DLVC-A1-project/runs/1nea168c)
- [wandb log file](dlvc_ss25\assignments\assignment_1\wandb\run-20250410_184454-1nea168c\files\output.log)


The test results are:

- Date: 10.04.2025
- Time: 20:25

```
test loss: 0.5646265126481841

accuracy: 0.8187
per class accuracy: 0.8187
Accuracy for class: plane is 0.84
Accuracy for class: car   is 0.90
Accuracy for class: bird  is 0.78
Accuracy for class: cat   is 0.69
Accuracy for class: deer  is 0.78
Accuracy for class: dog   is 0.69
Accuracy for class: frog  is 0.86
Accuracy for class: horse is 0.86
Accuracy for class: ship  is 0.91
Accuracy for class: truck is 0.88
```
---

### Implementation: Vanilla + Data Augmentation (random crop, horizontal flip) (Best Resnet)

learning rate: 0.003
learning rate scheduler: ExponentialLR(gamma=0.9)
batch size: 128
weight decay: 0
dropout rate: 0.0

The training and validations results can be found:
- [wandb training/validation plots](https://wandb.ai/saipcanhasbay-tu-wien/hasbay-DLVC-A1-project/runs/7qb0a2u6)
- [wandb log file](dlvc_ss25\assignments\assignment_1\wandb\run-20250409_211413-7qb0a2u6\files\output.log)


The test results are:

- Date: 08.04.2025
- Time: 20:17

```
test loss: 0.5368431700935846

accuracy: 0.8306
per class accuracy: 0.8306
Accuracy for class: plane is 0.86
Accuracy for class: car   is 0.91
Accuracy for class: bird  is 0.80
Accuracy for class: cat   is 0.66
Accuracy for class: deer  is 0.84
Accuracy for class: dog   is 0.70
Accuracy for class: frog  is 0.90
Accuracy for class: horse is 0.85
Accuracy for class: ship  is 0.91
Accuracy for class: truck is 0.88
```
---

### Implementation: Vanilla + Data Augmentation (random crop, horizontal flip, gaussian blur, random rotation) + Regularization (Weight Decay, Dropout)

learning rate: 0.003
learning rate scheduler: ExponentialLR(gamma=0.9)
batch size: 128
weight decay: 1e-5
dropout rate: 0.2

The training and validations results can be found:
- [wandb training/validation plots](https://wandb.ai/saipcanhasbay-tu-wien/hasbay-DLVC-A1-project/runs/vwcmcdf5)
- [wandb log file](dlvc_ss25\assignments\assignment_1\wandb\run-20250408_224310-vwcmcdf5\files\output.log)


The test results are:

- Date: 08.04.2025
- Time: 20:17

```
test loss: 0.6200299545933928

accuracy: 0.7923
per class accuracy: 0.7923
Accuracy for class: plane is 0.82
Accuracy for class: car   is 0.88
Accuracy for class: bird  is 0.72
Accuracy for class: cat   is 0.59
Accuracy for class: deer  is 0.76
Accuracy for class: dog   is 0.69
Accuracy for class: frog  is 0.87
Accuracy for class: horse is 0.84
Accuracy for class: ship  is 0.90
Accuracy for class: truck is 0.85
```
---

### Implementation: Vanilla + Data Augmentation (random crop, horizontal flip, gaussian blur, random rotation) + Regularization (Weight Decay, Dropout)

learning rate: 0.003
learning rate scheduler: ExponentialLR(gamma=0.9)
batch size: 128
weight decay: 1e-5
dropout rate: 0.3

The training and validations results can be found:
- [wandb training/validation plots](https://wandb.ai/saipcanhasbay-tu-wien/hasbay-DLVC-A1-project/runs/nisjnsrk)
- [wandb log file](dlvc_ss25\assignments\assignment_1\wandb\run-20250408_213933-nisjnsrk\files\output.log)


The test results are:

- Date: 08.04.2025
- Time: 20:17

```
test loss: 0.6200299545933928

accuracy: 0.7923
per class accuracy: 0.7923
Accuracy for class: plane is 0.82
Accuracy for class: car   is 0.88
Accuracy for class: bird  is 0.72
Accuracy for class: cat   is 0.59
Accuracy for class: deer  is 0.76
Accuracy for class: dog   is 0.69
Accuracy for class: frog  is 0.87
Accuracy for class: horse is 0.84
Accuracy for class: ship  is 0.90
Accuracy for class: truck is 0.85
```

---

### Implementation: Vanilla + Data Augmentation (random crop, horizontal flip, gaussian blur, random rotation) + Regularization (Weight Decay, Dropout)

learning rate: 0.003
learning rate scheduler: ExponentialLR(gamma=0.9)
batch size: 128
weight decay: 1e-4
dropout rate: 0.3

The training and validations results can be found:
- [wandb training/validation plots](https://wandb.ai/saipcanhasbay-tu-wien/hasbay-DLVC-A1-project/runs/nxorur79)
- [wandb log file](dlvc_ss25\assignments\assignment_1\wandb\run-20250408_205156-nxorur79\files\output.log)


The test results are:

- Date: 08.04.2025
- Time: 21:38

```
test loss: 0.6238287532631355

accuracy: 0.7932
per class accuracy: 0.7932
Accuracy for class: plane is 0.86
Accuracy for class: car   is 0.88
Accuracy for class: bird  is 0.75
Accuracy for class: cat   is 0.59
Accuracy for class: deer  is 0.77
Accuracy for class: dog   is 0.69
Accuracy for class: frog  is 0.87
Accuracy for class: horse is 0.83
Accuracy for class: ship  is 0.85
Accuracy for class: truck is 0.84
```

---

### Implementation: Vanilla + Data Augmentation (random crop, horizontal flip) + Regularization (Weight Decay, Dropout)

learning rate: 0.001
learning rate scheduler: ExponentialLR(gamma=0.9)
batch size: 128
weight decay: 1e-4
dropout rate: 0.3

The training and validations results can be found:
- [wandb training/validation plots](https://wandb.ai/saipcanhasbay-tu-wien/hasbay-DLVC-A1-project/runs/f24s5xd1?nw=nwusersaipcanhasbay)
- [wandb log file](dlvc_ss25\assignments\assignment_1\wandb\run-20250408_193220-f24s5xd1\files\output.log)


The test results are:

- Date: 08.04.2025
- Time: 20:17

```
test loss: 0.5791711316833014

accuracy: 0.8142
per class accuracy: 0.8142
Accuracy for class: plane is 0.86
Accuracy for class: car   is 0.90
Accuracy for class: bird  is 0.76
Accuracy for class: cat   is 0.67
Accuracy for class: deer  is 0.77
Accuracy for class: dog   is 0.72
Accuracy for class: frog  is 0.86
Accuracy for class: horse is 0.86
Accuracy for class: ship  is 0.88
Accuracy for class: truck is 0.88
```

---

### Implementation: Vanilla + Regularization (Weight Decay, Dropout)

learning rate: 0.001
learning rate scheduler: ExponentialLR(gamma=0.9)
batch size: 128
weight decay: 1e-4
dropout rate: 0.5 

The training and validations results can be found:
- [wandb training/validation plots](https://wandb.ai/saipcanhasbay-tu-wien/hasbay-DLVC-A1-project/runs/i2ye5x0n)
- [wandb log file](dlvc_ss25\assignments\assignment_1\wandb\run-20250408_175905-i2ye5x0n\files\output.log)


The test results are: TODO

- Date: 08.04.2025
- Time: 19:22

```
test loss: 1.5153045126154452

accuracy: 0.7547
per class accuracy: 0.7547
Accuracy for class: plane is 0.81
Accuracy for class: car   is 0.85
Accuracy for class: bird  is 0.67
Accuracy for class: cat   is 0.56
Accuracy for class: deer  is 0.70
Accuracy for class: dog   is 0.66
Accuracy for class: frog  is 0.81
Accuracy for class: horse is 0.80
Accuracy for class: ship  is 0.87
Accuracy for class: truck is 0.82
```

---

### Implementation: Vanilla + Data Augmentation (random crop, horizontal flip) + Regularization (Weight Decay, Dropout)

learning rate: 0.001
learning rate scheduler: ExponentialLR(gamma=0.9)
batch size: 128
weight decay: 1e-4
dropout rate: 0.5 

The training and validations results can be found:
- [wandb training/validation plots](https://wandb.ai/saipcanhasbay-tu-wien/hasbay-DLVC-A1-project/runs/5u96xvxx)
- [wandb log file](dlvc_ss25\assignments\assignment_1\wandb\run-20250408_163846-5u96xvxx\files\output.log)


The test results are:

- Date: 08.04.2025
- Time: 17:43

```
test loss: 0.5729648916027213

accuracy: 0.8155
per class accuracy: 0.8155
Accuracy for class: plane is 0.84
Accuracy for class: car   is 0.90
Accuracy for class: bird  is 0.78
Accuracy for class: cat   is 0.62
Accuracy for class: deer  is 0.79
Accuracy for class: dog   is 0.71
Accuracy for class: frog  is 0.90
Accuracy for class: horse is 0.85
Accuracy for class: ship  is 0.88
Accuracy for class: truck is 0.89
```

---

### Implementation: Vanilla + Data Augmentation (random crop, horizontal flip)

learning rate: 0.001
learning rate scheduler: ExponentialLR(gamma=0.9)
batch size: 128

The training and validations results can be found:
- [wandb training/validation plots](https://wandb.ai/saipcanhasbay-tu-wien/hasbay-DLVC-A1-project/runs/pcsbgasv?nw=nwusersaipcanhasbay)
- [wandb log file](dlvc_ss25\assignments\assignment_1\wandb\run-20250407_200634-pcsbgasv\files\output.log)


The test results are:

- Date: 07.04.2025
- Time: 21:39

```
test loss: 0.5727032470174983

accuracy: 0.8128
per class accuracy: 0.8128
Accuracy for class: plane is 0.86
Accuracy for class: car   is 0.89
Accuracy for class: bird  is 0.75
Accuracy for class: cat   is 0.60
Accuracy for class: deer  is 0.80
Accuracy for class: dog   is 0.72
Accuracy for class: frog  is 0.88
Accuracy for class: horse is 0.85
Accuracy for class: ship  is 0.91
Accuracy for class: truck is 0.87
```

---

### Implementation: Vanilla (i.e., no data augmentation or regularization)

learning rate: 0.001
learning rate scheduler: ExponentialLR(gamma=0.9)
batch size: 128

The training and validations results can be found:
- [wandb training/validation plots](https://wandb.ai/saipcanhasbay-tu-wien/hasbay-DLVC-A1-project/runs/gwdabrzq?nw=nwusersaipcanhasbay)
- [wandb log file](dlvc_ss25\assignments\assignment_1\wandb\run-20250407_182319-gwdabrzq\files\output.log)


The test results are:

- Date: 07.04.2025
- Time: 19:45

```
test loss: 1.6555386532711078

accuracy: 0.7571
per class accuracy: 0.7571
Accuracy for class: plane is 0.80
Accuracy for class: car   is 0.85
Accuracy for class: bird  is 0.67
Accuracy for class: cat   is 0.58
Accuracy for class: deer  is 0.71
Accuracy for class: dog   is 0.63
Accuracy for class: frog  is 0.82
Accuracy for class: horse is 0.83
Accuracy for class: ship  is 0.86
Accuracy for class: truck is 0.82
```