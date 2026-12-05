# CivetNet: Replacing Late CNN Stages with Compact Attention for Document Image Classification

[![Status: under submission](https://img.shields.io/badge/Status-Under%20submission-lightgrey)](#citation)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![PyTorch 2.14.1](https://img.shields.io/badge/PyTorch-2.14.1-EE4C2C)](requirements.txt)

**Authors**<br>
![Margi Cahyanti](https://img.shields.io/badge/Margi%20Cahyanti-5C2D91)<br>
![Achmad Benny Mutiara](https://img.shields.io/badge/Achmad%20Benny%20Mutiara-5C2D91)<br>
![Muhammad Subali](https://img.shields.io/badge/Muhammad%20Subali-5C2D91)<br>
![Ericks Rachmat Swedia](https://img.shields.io/badge/Ericks%20Rachmat%20Swedia-5C2D91)

Source code and trained models for the paper under submission to the International Journal on Document Analysis and
Recognition (IJDAR). The repository holds the model definitions of all 13 configurations, the training and evaluation
code, the ONNX export and CPU latency benchmark, an inference script, and the per-seed result tables. The trained
weights are attached to the [GitHub release](../../releases) and are not stored in the git history.

## Dataset

The class indices 0 to 6 follow the row order of Table 1.

**Table 1.** Class definitions and number of images in each partition

| Class | Definition | Training | Validation | Test | Total |
|---|---|---|---|---|---|
| Photograph | Formal portrait of the applicant with a plain background | 750 | 200 | 310 | 1,260 |
| Diploma | Senior high school diploma or equivalent, alone or with its transcript page | 750 | 200 | 310 | 1,260 |
| Family Card | Indonesian family card (Kartu Keluarga) | 750 | 200 | 310 | 1,260 |
| National Identity Card | Indonesian electronic identity card (e-KTP) | 750 | 200 | 310 | 1,260 |
| Statement Letter | Applicant statement to the university signed by the applicant and a parent or guardian | 750 | 200 | 310 | 1,260 |
| Regulation Document | Signed statement of compliance with the campus regulations | 750 | 200 | 310 | 1,260 |
| Unrecognized | Images outside the six target classes (Table 2) | 750 | 200 | 310 | 1,260 |
| Total |  | 5,250 | 1,400 | 2,170 | 8,820 |

![Fig. 1](assets/dataset_examples.png)

**Fig. 1.** Representative examples of the seven classes. Personal information in the admission documents has been redacted for publication. The three Unrecognized examples are taken, from left to right, from DocLayNet, MIDV-2020 and MS COCO. The MIDV-2020 image is licensed under CC BY-SA 2.5 and contains a face image produced with Generated Photos. The COCO photograph is "Naha Bus Terminal" by Kzaral, licensed under CC BY 2.0.

The DocLayNet example is licensed under CDLA-Permissive-1.0.

**Table 2.** Composition of the Unrecognized class by source

| Source | Content | Training | Validation | Test | Total |
|---|---|---|---|---|---|
| Non-target admission images | Admission uploads outside the six target classes | 596 | 178 | 277 | 1,051 |
| RVL-CDIP | General document images | 10 | 3 | 1 | 14 |
| DocLayNet | General document images | 15 | 1 | 4 | 20 |
| DIR300 | General document images | 15 | 1 | 2 | 18 |
| MIDV-2020 | Mock identity documents | 11 | 2 | 2 | 15 |
| Rico | Mobile application screenshots | 13 | 1 | 4 | 18 |
| CORD | Receipt images | 8 | 3 | 2 | 13 |
| MS COCO | Photographs outside the target portrait category | 22 | 0 | 2 | 24 |
| WIDER FACE | Photographs outside the target portrait category | 60 | 11 | 16 | 87 |
| Public datasets (subtotal) |  | 154 | 22 | 33 | 209 |
| Total |  | 750 | 200 | 310 | 1,260 |

## Architecture

CivetNet keeps the early stages of a pretrained EfficientNetV2-S and replaces the late CNN stages with a compact
Transformer encoder. For a 384 x 384 input the retained feature map is average-pooled to a 12 x 12 grid, projected
to 384 dimensions and prefixed with a class token, which gives 145 tokens. The encoder uses the first 2, 4 or 8 blocks
of ViT-S/16 (embedding dimension 384, six heads, MLP dimension 1,536). The final class token passes through layer
normalization and a linear classifier with seven outputs.

![Fig. 2](assets/architecture.png)

**Fig. 2.** Overall architecture of CivetNet. The retained EfficientNetV2-S stages depend on the truncation point (S4, S8 or S16). Tensor shapes exclude the batch dimension. The classifier output shown is for the seven-class university admission dataset. The RVL-CDIP classifier has 16 outputs.

![Fig. 3](assets/truncation_points.png)

**Fig. 3.** Retained and removed components of EfficientNetV2-S at each truncation point. Channels and output strides refer to the complete backbone. Stage width reflects the number of blocks in each stage.

**Table 3.** Architectural configurations of CivetNet. Each truncated configuration is evaluated with 2, 4 and 8 Transformer blocks

| Configuration | Output stride | Retained EfficientNetV2-S components | Retained feature map (C x H x W) | Average pooling (kernel = stride) | Projection input → output | Tokens | Transformer blocks |
|---|---|---|---|---|---|---|---|
| Civet-S4-2, -4, -8 | 4 | Stem, stages 1-2 | 48 x 96 x 96 | 8 x 8 | 48 → 384 | 145 | 2, 4, 8 |
| Civet-S8-2, -4, -8 | 8 | Stem, stages 1-3 | 64 x 48 x 48 | 4 x 4 | 64 → 384 | 145 | 2, 4, 8 |
| Civet-S16-2, -4, -8 | 16 | Stem, stages 1-5 | 160 x 24 x 24 | 2 x 2 | 160 → 384 | 145 | 2, 4, 8 |
| Civet-Full-4 (control) | 32 | Stem, stages 1-6, terminal 1 x 1 convolution | 1,280 x 12 x 12 | None | 1,280 → 384 | 145 | 4 |

The baselines are EfficientNetV2-S, ViT-S/16 and CvT-13, each with a seven-class linear classifier.

The CNN stages start from `tf_efficientnetv2_s.in21k_ft_in1k` (timm). The Transformer blocks, class token, final
layer normalization and positional embeddings (resized from 14 x 14 to 12 x 12 with bicubic interpolation) start from
`vit_small_patch16_224.augreg_in21k_ft_in1k` (timm). The baselines start from `tf_efficientnetv2_s.in21k_ft_in1k`,
`vit_small_patch16_384.augreg_in21k_ft_in1k` (timm) and `microsoft/cvt-13-384-22k` (Hugging Face).

## Repository layout

```
civetnet.py       model definitions of the 13 configurations, checkpoint loading
data.py           preprocessing, dataset reading and training augmentation
train.py          fine-tuning with the training settings of each model family
evaluate.py       FP32 evaluation: accuracy, macro-F1, false rejection, misassignment, false acceptance
export_onnx.py    FP32 ONNX export with an output check against PyTorch
benchmark.py      parameters, GFLOPs, ONNX size and CPU latency
predict.py        inference on image files with a .pt or .onnx model
build_rvl_cdip.py builds the balanced subset of RVL-CDIP from the official archive
manifest/         manifest_rvl_cdip_balanced.csv and info_sampling.json of the RVL-CDIP subset
results/          classification_per_seed.csv (65 runs), efficiency.csv (13 configurations) and
                  rvl_cdip_per_seed.csv (25 runs on RVL-CDIP)
assets/           figures of the paper (Fig. 1 to Fig. 5)
```

## Setup

The paper used Windows 11, Python 3.13.9, PyTorch 2.14.1 (CUDA 12.6), torchvision 0.29.1, timm 1.0.31, Hugging Face
Transformers 5.23.0 and ONNX Runtime 1.23.2. Install the PyTorch build that matches your GPU first, then the rest:

```bash
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Inference on CPU (`predict.py`, `export_onnx.py`, `benchmark.py`) works with the CPU build of PyTorch.

## Usage

Download a checkpoint from the release page, then:

```bash
python predict.py --weights civet-s16-4_seed0.pt image1.jpg image2.png
python predict.py --weights civet-s16-4_seed0.onnx --config Civet-S16-4 folder_with_images
```

Each output line gives the file, the predicted class and the probability of that class.

In Python:

```python
from predict import Classifier

clf = Classifier("civet-s16-4_seed0.pt")
prob = clf("image.jpg")
print(clf.classes[prob.argmax()], prob.max())
```

### Example

The six target classes are admission documents with personal data, so no public example of them is available. The
example below is a public photograph from the COCO 2017 validation set that is not part of the dataset. It is not a
document, so the expected class is Unrecognized.

```bash
curl -O http://images.cocodataset.org/val2017/000000039769.jpg
python predict.py --weights civet-s16-4_seed0.pt 000000039769.jpg
python predict.py --weights civet-s16-4_seed0.onnx --config Civet-S16-4 000000039769.jpg
```

Both commands print:

```
000000039769.jpg	Unrecognized	0.9271
```

### Checkpoint format

Each `.pt` file holds `config`, `classes`, `image_size`, `seed`, `epoch` and `state_dict`. Load one with
`civetnet.load_checkpoint(path)`. A checkpoint loads without network access, except CvT-13, which reads the model
configuration of `microsoft/cvt-13-384-22k` from the Hugging Face Hub.

## Preprocessing

EXIF orientation is applied, transparent regions are filled with white and the image is converted to RGB. The longer
side is resized to 512 px with area interpolation for downsampling and bicubic interpolation for upsampling, and the
result is stored as JPEG with quality 95. The model input is that image resized to 384 x 384 with bicubic
interpolation without keeping the aspect ratio. Normalization uses mean 0.5 and standard deviation 0.5, except for
CvT-13, which uses the ImageNet statistics. Training augmentation is a random affine transform with a scale factor
from 0.95 to 1.05 and a translation within 3% of the image size (bilinear, border replication).

## Training and evaluation

The dataset is expected as `<data_root>/{train,val,test}/<class folder>/*.jpg` (or `*.tif`). The class folders are
named as in Table 1, listed in class order in `<data_root>/classes.txt`, or given in class order with
`--class-dirs`. The number of classes of the model is the number of class folders. The stored 512 px JPEG images are
written to `--cache` on the first run.

```bash
python train.py --data-root DATA --config Civet-S16-4 --seeds 0 1 2 3 4 --out runs
python evaluate.py --data-root DATA --checkpoints runs/Civet-S16-4/seed*/checkpoint.pt --out results/eval.csv
```

**Table 4.** Training configurations of each model family

| Setting | CivetNet (10 configurations) | EfficientNetV2-S | ViT-S/16 | CvT-13 |
|---|---|---|---|---|
| Pretrained weights | EfficientNetV2-S (ImageNet-21k → 1k) and ViT-S/16 at 224 x 224 (ImageNet-21k → 1k) | EfficientNetV2-S (ImageNet-21k → 1k) | ViT-S/16 at 384 x 384 (ImageNet-21k → 1k) | CvT-13 at 384 x 384 (ImageNet-22k → 1k) |
| Optimizer | AdamW, β1 = 0.9, β2 = 0.999, ε = 10^-8 | RMSpropTF, α = 0.9, momentum 0.9, ε = 10^-3 | SGD, momentum 0.9 | SGD, momentum 0.9 |
| Base learning rate | CNN stages 1 x 10^-3, Transformer blocks 3 x 10^-5, remaining parameters 3 x 10^-3 | 1 x 10^-3 (all parameters) | 0.03 | 0.01 |
| Weight decay | 0.01 (all parameters) | 0 | 0 | 0 |
| Loss | Cross-entropy, label smoothing 0.1 | Cross-entropy, label smoothing 0.1 | Cross-entropy | Cross-entropy |
| Micro-batch x accumulation steps | 16 x 4 | 16 x 4 | 16 x 32 | 8 x 64 |
| Nominal effective batch size | 64 | 64 | 512 | 512 |
| Optimizer steps per epoch / total | 82 / 1,230 | 82 / 1,230 | 10 / 150 | 10 / 150 |
| Freezing | CNN stages and Transformer blocks frozen in epochs 1-2, then an 82-step group warmup | None | None | None |
| Stochastic depth | CNN: rate schedule of the complete backbone (maximum 0.2). Transformer blocks: 0 | 0.2 | 0 | 0, 0 and 0.1 per stage |
| Dropout | 0.1 (token embeddings, attention weights, MLP) | 0 (timm default) | 0 (timm default) | 0 (checkpoint configuration) |
| Classifier initialization | Truncated normal (std 0.02), bias 0 | timm default | Zero | Zero |

For ViT-S/16 and CvT-13, residual gradients carry over to the first optimizer step of the next epoch. For the RVL-CDIP subset, CivetNet and EfficientNetV2-S use 187 optimizer steps per epoch and 2,805 steps in total. The additional warmup after unfreezing in CivetNet comprises 187 optimizer steps. Residual gradients carry over to the first optimizer step of the next epoch.

All models use 15 epochs, a linear warmup over the first epoch followed by cosine decay, gradient clipping at norm
1.0 and FP16 mixed precision with gradient scaling. The epoch-15 checkpoint is used. Seeds 0 to 4 control the
initialization, data order, augmentation and stochastic regularization. Evaluation runs on the GPU with FP32 inference
and a batch size of 32, with TF32 disabled so that newer GPUs give the same FP32 results. GPU training is not bit-wise deterministic, so a new run gives close but not identical numbers.

## Results

The tables and figures below are those of the paper. The per-seed values are in
`results/classification_per_seed.csv` (65 runs) and the complexity and latency values in `results/efficiency.csv`.
GFLOPs count one multiply-accumulate as two operations for one 384 x 384 image. Latency is measured with ONNX Runtime
1.23.2 on an Intel Core i7-10875H, FP32 ONNX (opset 17), batch size 1, 10 warmup and 60 timed runs.

**Table 5.** Classification performance, model complexity and CPU inference latency on the university admission dataset. Accuracy and macro-F1 are reported as mean ± sample standard deviation across five random seeds. Error counts represent the mean per run, with the minimum and maximum test error counts given in parentheses. Model size refers to the FP32 ONNX file size. Median latencies are reported for one (1T) and four (4T) intra-op threads. Differences in the text are calculated from unrounded values.

| Configuration | Validation accuracy (%) | Validation errors | Test accuracy (%) | Test macro-F1 (%) | Test errors (range) | Parameters (M) | GFLOPs | ONNX size (MB) | Median 1T (ms) | Median 4T (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| Civet-S4-2 | 98.97 ± 0.15 | 14.4 | 97.95 ± 0.11 | 97.97 ± 0.10 | 44.4 (42-47) | 3.94 | 7.47 | 15.8 | 83.9 | 28.7 |
| Civet-S4-4 | 99.00 ± 0.13 | 14.0 | 98.12 ± 0.05 | 98.13 ± 0.05 | 40.8 (39-42) | 7.49 | 8.56 | 30.1 | 96.1 | 32.3 |
| Civet-S4-8 | 98.76 ± 0.16 | 17.4 | 97.98 ± 0.05 | 97.99 ± 0.05 | 43.8 (42-45) | 14.59 | 10.74 | 58.6 | 121.3 | 43.0 |
| Civet-S8-2 | 99.17 ± 0.16 | 11.6 | 98.20 ± 0.12 | 98.22 ± 0.12 | 39.0 (36-42) | 4.54 | 10.18 | 18.2 | 110.7 | 36.8 |
| Civet-S8-4 | 99.23 ± 0.24 | 10.8 | 98.18 ± 0.16 | 98.19 ± 0.16 | 39.6 (35-44) | 8.09 | 11.27 | 32.5 | 123.6 | 41.8 |
| Civet-S8-8 | 99.13 ± 0.19 | 12.2 | 98.10 ± 0.15 | 98.11 ± 0.16 | 41.2 (37-45) | 15.18 | 13.45 | 61.0 | 148.3 | 50.2 |
| Civet-S16-2 | 99.57 ± 0.44 | 6.0 | 98.29 ± 0.15 | 98.31 ± 0.14 | 37.2 (35-43) | 8.96 | 14.26 | 35.9 | 165.6 | 53.6 |
| Civet-S16-4 | 99.74 ± 0.10 | 3.6 | 98.46 ± 0.03 | 98.48 ± 0.02 | 33.4 (33-34) | 12.50 | 15.35 | 50.1 | 182.1 | 57.5 |
| Civet-S16-8 | 99.77 ± 0.09 | 3.2 | 98.40 ± 0.04 | 98.41 ± 0.04 | 34.8 (34-36) | 19.60 | 17.53 | 78.6 | 208.0 | 66.2 |
| Civet-Full-4 | 99.80 ± 0.06 | 2.8 | 98.40 ± 0.06 | 98.41 ± 0.06 | 34.8 (33-36) | 27.83 | 19.05 | 111.3 | 224.2 | 74.2 |
| EfficientNetV2-S | 99.81 ± 0.08 | 2.6 | 98.38 ± 0.05 | 98.40 ± 0.05 | 35.2 (34-37) | 20.19 | 16.73 | 80.6 | 196.5 | 64.3 |
| ViT-S/16 | 99.69 ± 0.04 | 4.4 | 98.34 ± 0.09 | 98.36 ± 0.08 | 36.0 (34-38) | 21.81 | 30.98 | 87.4 | 352.6 | 124.7 |
| CvT-13 | 99.26 ± 0.06 | 10.4 | 98.35 ± 0.08 | 98.36 ± 0.08 | 35.8 (34-38) | 19.62 | 32.54 | 78.7 | 449.8 | 198.9 |

**Table 6.** Mean test error counts by operational error type on the university admission dataset across five random seeds. False rejection and misassignment refer to 1,860 target images. False acceptance is reported separately for 277 non-target admission images and 33 public dataset images.

| Configuration | False rejection | Misassignment | False acceptance (admission images) | False acceptance (public images) | Total |
|---|---|---|---|---|---|
| Civet-S4-2 | 27.8 | 4.2 | 12.2 | 0.2 | 44.4 |
| Civet-S4-4 | 29.2 | 1.8 | 9.4 | 0.4 | 40.8 |
| Civet-S4-8 | 27.8 | 3.8 | 12.0 | 0.2 | 43.8 |
| Civet-S8-2 | 30.0 | 1.6 | 7.2 | 0.2 | 39.0 |
| Civet-S8-4 | 29.6 | 1.8 | 8.0 | 0.2 | 39.6 |
| Civet-S8-8 | 26.2 | 4.2 | 10.6 | 0.2 | 41.2 |
| Civet-S16-2 | 32.2 | 1.8 | 3.0 | 0.2 | 37.2 |
| Civet-S16-4 | 28.2 | 2.0 | 3.0 | 0.2 | 33.4 |
| Civet-S16-8 | 28.8 | 2.0 | 3.8 | 0.2 | 34.8 |
| Civet-Full-4 | 29.2 | 2.0 | 3.6 | 0.0 | 34.8 |
| EfficientNetV2-S | 29.4 | 2.4 | 3.4 | 0.0 | 35.2 |
| ViT-S/16 | 29.8 | 2.0 | 4.2 | 0.0 | 36.0 |
| CvT-13 | 25.6 | 2.8 | 7.4 | 0.0 | 35.8 |

![Fig. 4](assets/truncation_depth.png)

**Fig. 4.** Effect of CNN truncation and Transformer depth on the university admission dataset. (a) Mean test accuracy ± sample standard deviation across five seeds and (b) median CPU inference latency using one and four threads at a fixed depth of four Transformer blocks. (c) Mean test accuracy ± sample standard deviation and (d) median four-thread CPU inference latency across Transformer depths at each CNN truncation point. Reference lines and the shaded accuracy band represent EfficientNetV2-S.

![Fig. 5](assets/accuracy_latency.png)

**Fig. 5.** Pareto frontier of mean test accuracy and median four-thread CPU inference latency across 13 configurations evaluated on the university admission dataset. Error bars represent the sample standard deviation across five seeds. The horizontal axis uses a logarithmic scale. The connecting line indicates the non-dominated configurations.

Parameters and GFLOPs are reproduced from the model definitions alone:

```bash
python benchmark.py --configs all
python benchmark.py --checkpoints civet-s16-4_seed0.pt
```

Latency depends on the CPU, so numbers on other hardware differ from the table.

## Released models

The checkpoints are the epoch-15 weights of the runs reported above. Test errors are counted with `evaluate.py`
(FP32) on the 2,170 test images.

| File | Configuration | Seed | Size (MB) | Test accuracy (%) | Test errors (of 2,170) |
|---|---|---|---|---|---|
| `civet-s16-4_seed0.pt` | Civet-S16-4 | 0 | 50.4 | 98.48 | 33 |
| `civet-s16-4_seed1.pt` | Civet-S16-4 | 1 | 50.4 | 98.48 | 33 |
| `civet-s16-4_seed2.pt` | Civet-S16-4 | 2 | 50.4 | 98.43 | 34 |
| `civet-s16-4_seed3.pt` | Civet-S16-4 | 3 | 50.4 | 98.43 | 34 |
| `civet-s16-4_seed4.pt` | Civet-S16-4 | 4 | 50.4 | 98.48 | 33 |
| `civet-s4-2_seed0.pt` | Civet-S4-2 | 0 | 15.8 | 97.93 | 45 |
| `civet-s4-4_seed0.pt` | Civet-S4-4 | 0 | 30.0 | 98.20 | 39 |
| `civet-s4-8_seed0.pt` | Civet-S4-8 | 0 | 58.4 | 97.93 | 45 |
| `civet-s8-2_seed0.pt` | Civet-S8-2 | 0 | 18.2 | 98.20 | 39 |
| `civet-s8-4_seed0.pt` | Civet-S8-4 | 0 | 32.4 | 98.25 | 38 |
| `civet-s8-8_seed0.pt` | Civet-S8-8 | 0 | 60.8 | 97.97 | 44 |
| `civet-s16-2_seed0.pt` | Civet-S16-2 | 0 | 36.2 | 98.34 | 36 |
| `civet-s16-8_seed0.pt` | Civet-S16-8 | 0 | 78.8 | 98.39 | 35 |
| `civet-full-4_seed0.pt` | Civet-Full-4 | 0 | 112.2 | 98.34 | 36 |
| `efficientnetv2-s_seed0.pt` | EfficientNetV2-S | 0 | 81.6 | 98.39 | 35 |
| `vit-s16_seed0.pt` | ViT-S/16 | 0 | 87.3 | 98.43 | 34 |
| `cvt-13_seed0.pt` | CvT-13 | 0 | 78.7 | 98.43 | 34 |
| `civet-s16-4_seed0.onnx` | Civet-S16-4 | 0 | 50.1 | 98.48 | 33 |

`civet-s16-4_seed0.onnx` is the FP32 ONNX export of `civet-s16-4_seed0.pt` made with `export_onnx.py` (opset 17,
input `image` of shape 1 x 3 x 384 x 384, output `logits`).

## Additional evaluation on RVL-CDIP

EfficientNetV2-S, Civet-S4-4, Civet-S8-4, Civet-S16-4 and Civet-Full-4 were also trained and tested on a balanced
subset of
RVL-CDIP (https://adamharley.com/rvl-cdip/), with 16 classes and grayscale images.

### Subset

The subset uses the official 16 classes and the official train, validation and test splits. It takes 750 training,
200 validation and 310 test images per class, which gives 12,000, 3,200 and 4,960 images. For each split and class,
the candidate paths are sorted and permuted with `numpy.random.RandomState(42)`, and images are taken in that order.
The splits are processed in the order train, validation, test. A validation candidate is skipped if its file is
identical (MD5) to a selected training image or if its 256-bit difference hash (dHash) is within Hamming distance 10
of one. A test candidate is skipped under the same rule against the selected training and validation images. This
skipped 132 validation and 217 test candidates. In the final subset no file is shared across splits and the nearest
cross-split dHash distance is 11. The training seeds do not change the subset.

`manifest/manifest_rvl_cdip_balanced.csv` lists the 20,160 images with the columns `id` (official relative path
without extension, with `/` replaced by `_`), `sumber_path` (official relative path), `kelas` (class name), `y`
(official class index), `split` and `urutan_acak` (position in the seeded permutation). `manifest/info_sampling.json`
records the sampling rule, the counts and the SHA-256 of the archive and the manifest. The images themselves are not
redistributed.

Build the subset from the official archive `rvl-cdip.tar.gz` and the label files `train.txt`, `val.txt` and
`test.txt` that are distributed with it, both from the source above. `--labels` is the folder
that holds the three label files:

```bash
python build_rvl_cdip.py --archive rvl-cdip.tar.gz --labels labels --out rvl_cdip --manifest manifest/manifest_rvl_cdip_balanced.csv
```

This reads the archive once and writes the original TIFF files to `rvl_cdip/{train,val,test}/<class>/<id>.tif`
together with `rvl_cdip/classes.txt`. Without `--manifest` the script repeats the sampling and the near-duplicate
filter and writes a new manifest and `info_sampling.json` to `rvl_cdip/`, which are identical to the files in
`manifest/`.

### Training and evaluation

The same `train.py` and `evaluate.py` are used, with the same settings as above (micro-batch 16 x accumulation 4 for
all five models). The class folders and the 16 classifier outputs come from `rvl_cdip/classes.txt`. The grayscale
images go through the same preprocessing and are read as RGB with three identical channels.

```bash
python train.py --data-root rvl_cdip --config Civet-S16-4 --seeds 0 1 2 3 4 --out runs_rvl --cache cache_rvl
python evaluate.py --data-root rvl_cdip --checkpoints runs_rvl/Civet-S16-4/seed*/checkpoint.pt --cache cache_rvl --out results/eval_rvl.csv
```

With 12,000 training images one epoch has 187 optimizer steps, so training takes 2,805 steps.

### Results

Test results at epoch 15 with FP32 inference, five seeds per model (`results/rvl_cdip_per_seed.csv`).

**Table 7.** Classification performance and parameter count of EfficientNetV2-S and four CivetNet configurations on the balanced subset of RVL-CDIP. Accuracy and macro-F1 are reported as mean ± sample standard deviation across five random seeds. Mean test error counts are calculated across five runs on the same test partition of 4,960 images. The Transformer depth is fixed at four blocks for all CivetNet configurations. Parameter counts refer to the models with 16 output classes. Differences in the text are calculated from unrounded values.

| Model | Params (M) | Val. Acc. (%) | Test Acc. (%) | Test Macro-F1 (%) | Mean Test Errors |
|---|---|---|---|---|---|
| EfficientNetV2-S | 20.20 | 83.93 ± 0.46 | 84.41 ± 0.34 | 84.36 ± 0.37 | 773.4 |
| Civet-S4-4 | 7.49 | 76.63 ± 0.99 | 77.15 ± 0.57 | 77.12 ± 0.61 | 1,133.2 |
| Civet-S8-4 | 8.09 | 80.09 ± 0.48 | 80.67 ± 0.65 | 80.66 ± 0.67 | 958.6 |
| Civet-S16-4 | 12.51 | 85.63 ± 0.30 | 85.74 ± 0.17 | 85.71 ± 0.18 | 707.2 |
| Civet-Full-4 | 27.83 | 86.32 ± 0.33 | 86.37 ± 0.27 | 86.39 ± 0.28 | 676.2 |

### Released models

The 25 checkpoints are attached to [release v1.1](../../releases/tag/v1.1). Each holds the 16 RVL-CDIP class names in
`classes`. Test errors are counted with `evaluate.py` (FP32) on the 4,960 test images.

| File | Model | Seed | Size (MB) | Test accuracy (%) | Test errors |
|---|---|---|---|---|---|
| `rvl-cdip_efficientnetv2-s_seed0.pt` | EfficientNetV2-S | 0 | 81.7 | 84.70 | 759 |
| `rvl-cdip_efficientnetv2-s_seed1.pt` | EfficientNetV2-S | 1 | 81.7 | 84.72 | 758 |
| `rvl-cdip_efficientnetv2-s_seed2.pt` | EfficientNetV2-S | 2 | 81.7 | 84.35 | 776 |
| `rvl-cdip_efficientnetv2-s_seed3.pt` | EfficientNetV2-S | 3 | 81.7 | 83.87 | 800 |
| `rvl-cdip_efficientnetv2-s_seed4.pt` | EfficientNetV2-S | 4 | 81.7 | 84.40 | 774 |
| `rvl-cdip_civet-s4-4_seed0.pt` | Civet-S4-4 | 0 | 30.0 | 78.02 | 1090 |
| `rvl-cdip_civet-s4-4_seed1.pt` | Civet-S4-4 | 1 | 30.0 | 77.32 | 1125 |
| `rvl-cdip_civet-s4-4_seed2.pt` | Civet-S4-4 | 2 | 30.0 | 76.59 | 1161 |
| `rvl-cdip_civet-s4-4_seed3.pt` | Civet-S4-4 | 3 | 30.0 | 76.69 | 1156 |
| `rvl-cdip_civet-s4-4_seed4.pt` | Civet-S4-4 | 4 | 30.0 | 77.14 | 1134 |
| `rvl-cdip_civet-s8-4_seed0.pt` | Civet-S8-4 | 0 | 32.4 | 81.23 | 931 |
| `rvl-cdip_civet-s8-4_seed1.pt` | Civet-S8-4 | 1 | 32.4 | 81.37 | 924 |
| `rvl-cdip_civet-s8-4_seed2.pt` | Civet-S8-4 | 2 | 32.4 | 79.76 | 1004 |
| `rvl-cdip_civet-s8-4_seed3.pt` | Civet-S8-4 | 3 | 32.4 | 80.44 | 970 |
| `rvl-cdip_civet-s8-4_seed4.pt` | Civet-S8-4 | 4 | 32.4 | 80.56 | 964 |
| `rvl-cdip_civet-s16-4_seed0.pt` | Civet-S16-4 | 0 | 50.4 | 85.77 | 706 |
| `rvl-cdip_civet-s16-4_seed1.pt` | Civet-S16-4 | 1 | 50.4 | 85.62 | 713 |
| `rvl-cdip_civet-s16-4_seed2.pt` | Civet-S16-4 | 2 | 50.4 | 85.58 | 715 |
| `rvl-cdip_civet-s16-4_seed3.pt` | Civet-S16-4 | 3 | 50.4 | 86.03 | 693 |
| `rvl-cdip_civet-s16-4_seed4.pt` | Civet-S16-4 | 4 | 50.4 | 85.71 | 709 |
| `rvl-cdip_civet-full-4_seed0.pt` | Civet-Full-4 | 0 | 112.2 | 86.75 | 657 |
| `rvl-cdip_civet-full-4_seed1.pt` | Civet-Full-4 | 1 | 112.2 | 86.11 | 689 |
| `rvl-cdip_civet-full-4_seed2.pt` | Civet-Full-4 | 2 | 112.2 | 86.21 | 684 |
| `rvl-cdip_civet-full-4_seed3.pt` | Civet-Full-4 | 3 | 112.2 | 86.21 | 684 |
| `rvl-cdip_civet-full-4_seed4.pt` | Civet-Full-4 | 4 | 112.2 | 86.55 | 667 |

```bash
python predict.py --weights rvl-cdip_civet-s16-4_seed0.pt page.tif
```

## Data availability

The admission images contain personal data of the applicants, so the dataset is not released. The released models
output a class label and class probabilities only. The RVL-CDIP subset is defined by
`manifest/manifest_rvl_cdip_balanced.csv` and is rebuilt from the official archive with `build_rvl_cdip.py`.

## License

The code and the released weights are under the [MIT License](LICENSE). The pretrained weights that the models start
from keep their own licenses: the timm EfficientNetV2-S and ViT-S/16 weights and the Hugging Face CvT-13 weights are
released under Apache-2.0.

## Citation

The paper is under submission. Until it is published, please cite:

```bibtex
@article{cahyanti2026civetnet,
  title   = {CivetNet: Replacing Late CNN Stages with Compact Attention for Document Image Classification},
  author  = {Cahyanti, Margi and Mutiara, Achmad Benny and Subali, Muhammad and Swedia, Ericks Rachmat},
  journal = {International Journal on Document Analysis and Recognition},
  year    = {2026},
  note    = {Under submission}
}
```
