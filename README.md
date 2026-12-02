Landslide Segmentation on Landslide4Sense: Baselines vs RTP-Net


This project builds a fair benchmark for landslide segmentation on the Landslide4Sense dataset and tests one new architecture, RTP-Net (Radiometry-aware, Topography-conditioned Prototype Network), against it. All models are trained and scored under one shared protocol, so any difference in the numbers comes from the model and not from the setup.

1. Summary of results
Every deep model lands within about 2.3 F1 points of the others. The non-learned references are far below them.
RTP-Net (V2) did not beat the plain U-Net. It matches the U-Net family inside seed noise while using 0.54M parameters against 1.95M, about 3.6 times fewer.
RTP-Net raises fewer false alarms on tiles that contain no landslide (14.9% against 16.6% to 18.0% for the U-Nets) and recalls small objects about as well.
Zeroing the terrain input at inference drops validation F1 from 0.768 to 0.599, so the model genuinely relies on slope and elevation.
The foreground prototypes collapse into near-duplicates (cosine similarity 0.998 to 1.000), so the prototype head adds little. We report this as a limitation.

Full numbers are in section 7.

2. Repository contents
File	Purpose
l4s_common.py	Shared protocol: data cache, spatial split, leakage audit, normalisation, augmentation, losses, training loop, metrics. Every model imports this, so settings cannot drift between scripts.
l4s_benchmark.py	Baseline benchmark: classical reference points, the deep model zoo, the random-split comparison, charts.
rtpnet_experiment-2.py	RTP-Net variants, their losses, ablations, test-time augmentation and seed ensemble extras, and the comparison against the benchmark.

Both experiment files are written as notebooks with # %% cell markers. Open them in VS Code to run cell by cell, or run them as plain scripts.

3. Dataset
3.1 About the data

Source: Landslide4Sense-2022 on GitHub (IARAI), with the files archived on Zenodo.

Landslide4Sense is a multi-sensor benchmark built from landslide-affected regions around the world between 2015 and 2021. Each sample is a 128 x 128 patch at roughly 10 m per pixel with 14 channels:

Channels	Content
B1 to B12	Sentinel-2 multispectral bands
13	Slope (ALOS PALSAR)
14	Digital elevation model (ALOS PALSAR)

Labels are binary per pixel: 0 for non-landslide, 1 for landslide. Only about 2.3% of pixels are landslide, so the classes are heavily imbalanced.

3.2 Which part of the dataset we use

The official release has three folders: TrainData (3,799 patches), ValidData (245 patches) and TestData (800 patches). Labels exist only for TrainData. The masks for the other two were withheld for the original competition.

This project uses TrainData only. The official ValidData and TestData folders are not used anywhere, and you do not need to download them. Since they carry no masks, they cannot be scored. Our own training, validation and test sets are all carved out of the 3,799 labelled TrainData patches (see section 4).

3.3 Download

The dataset is hosted on Zenodo (DOI 10.5281/zenodo.10463239, licence CC BY 4.0). You only need TrainData.zip, which is about 2.5 GB.

bash
# run from the folder that contains the three .py files
mkdir -p archive && cd archive

# download TrainData only
wget -O TrainData.zip "https://zenodo.org/records/10463239/files/TrainData.zip?download=1"

# check the download (expected md5: 408f09247e3dd256458bc2f6e9edbffb)
md5sum TrainData.zip

# unpack
unzip -q TrainData.zip
cd ..

On Windows PowerShell:

powershell
mkdir archive; cd archive
Invoke-WebRequest "https://zenodo.org/records/10463239/files/TrainData.zip?download=1" -OutFile TrainData.zip
Get-FileHash TrainData.zip -Algorithm MD5     # expected: 408F09247E3DD256458BC2F6E9EDBFFB
Expand-Archive TrainData.zip .
cd ..

Dataset source (official Landslide4Sense repository): https://github.com/iarai/Landslide4Sense-2022/tree/main/dataset

The data is also hosted on Zenodo (link above) and mirrored on Hugging Face (ibm-nasa-geospatial/Landslide4sense). The Hugging Face copy uses a different folder layout (images/train, annotations/train), so rename it to the layout below before running anything.

3.4 Expected folder layout

The code looks for the data in archive/ next to the scripts, or in an archive/ folder one level above them. On Kaggle it also searches the input folders automatically. After unpacking you should have:

archive/
  TrainData/
    img/
      image_1.h5
      ...
      image_3799.h5
    mask/
      mask_1.h5
      ...
      mask_3799.h5

Quick check that everything is in place:

bash
ls archive/TrainData/img | wc -l     # expect 3799
ls archive/TrainData/mask | wc -l    # expect 3799

On the first run the code packs these files into float16 arrays under cache/ (about 1.8 GB in memory when loaded). Later runs reuse the cache and no longer touch the raw files.

4. Experimental protocol

All settings live in the PROTOCOL dictionary in l4s_common.py.

Spatial split. The patches are neighbouring map tiles, so a random split leaks: a landslide that crosses a tile edge appears in both training and evaluation. We use a blocked split instead.

The 3,799 patch ids are cut into 20 contiguous blocks of about 190 patches.
The blocks are grouped into three thirds of the map. From each third, one block goes to validation and one to test, so both sets cover every region.
Among many random choices, we keep the one whose validation and test landslide share is closest to the training share. This uses mask statistics only and never a model.
A gap of 42 patches on each side of every validation and test block is removed from training. 42 is one full map row (41) plus one, which also removes diagonal contacts.

The result is 2,155 training, 570 validation and 570 test patches, with about 2.3% to 2.4% landslide pixels in each.

Leakage audit. A neighbour graph is recovered from the pixel values alone, by matching tile edges. The code then counts edge and corner contacts between tiles of different splits and stops with an error if there are any. The reported split has zero.

Training. Same for every model:

Setting	Value
Loss	BCE + Dice (unless a model defines its own)
Optimiser	learning rate 1e-3, weight decay 1e-4, 1 warm-up epoch, gradient clipping 1.0
Schedule	reduce on plateau (factor 0.5, patience 4)
Early stopping	patience 10 on validation F1, at most 150 epochs
Batch size	16
Augmentation	8 flips and rotations, training only
Normalisation	per-channel mean and standard deviation from training patches only
Threshold	0.5
Seeds	0, 1, 2

Metrics. F1, IoU, precision and recall are for the landslide class only. This is the headline number. Macro F1 and mIoU average landslide and background, and are pushed up by the background class (background F1 is about 0.993), so they compress differences between models. We report them but do not rank by them.

5. Models

Baselines (l4s_benchmark.py)

Classical references: all-zero prediction (B0), NDVI plus slope rule (B1), per-pixel random forest (B2).
Deep models, all trained from scratch with 14 input channels: a small U-Net, Attention U-Net, ResUNet (ResNet-34 encoder), U-Net++ and DeepLabV3+, with FPN, PSPNet, MANet and SegFormer-B0 also available through the zoo.

RTP-Net V2 (rtpnet_experiment-2.py), 0.54M parameters:

A dual-view optical encoder whose two views are merged by concatenation and a 1 x 1 convolution.
A separate terrain encoder for slope and elevation.
Residual fusion with independent sigmoid gates for optical and terrain features.
A U-Net style decoder.
A residual head that adds a scaled prototype logit (3 foreground and 4 background prototypes) to the CNN logits.

The script also defines opt-in ablation variants (Tversky losses, one revised part at a time, deep supervision, attention terms). Only RTPNet-B and RTPNet-V2 run by default.

6. Setup and running
6.1 Requirements

A CUDA GPU is expected. A real run refuses to start on CPU unless L4S_ALLOW_CPU=1 is set, because training to convergence on CPU takes days.

bash
# install a CUDA build of pytorch first (https://pytorch.org/get-started/locally), then:
pip install numpy pandas matplotlib h5py scikit-learn scikit-image segmentation-models-pytorch

# confirm the gpu is visible
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
6.2 Smoke test

Run one epoch on a small subset to confirm the pipeline works end to end. Smoke results are tagged separately and never mix with real runs.

bash
L4S_SMOKE=1 python l4s_benchmark.py
6.3 Full runs

Run the benchmark first, since the RTP-Net script compares against its results.

bash
python l4s_benchmark.py
python rtpnet_experiment-2.py

Finished runs are skipped and interrupted runs resume from their last epoch, so it is safe to stop and restart.

6.4 Options
Variable	Used by	Meaning
L4S_SPLITS	benchmark	block, random or both (default block,random)
L4S_MODELS	benchmark	comma-separated models from the zoo
L4S_CLASSICAL	benchmark	0 to skip the classical references
L4S_RTP_MODELS	RTP-Net	variants to train (default RTPNet-B,RTPNet-V2)
L4S_TTA	RTP-Net	0 to skip test-time augmentation and the seed ensemble
L4S_SEEDS	both	for example 0,1,2
L4S_DEVICE	both	cuda, cuda:1, mps or cpu
L4S_ALLOW_CPU	both	1 to allow a CPU or Apple GPU run
L4S_CACHE, L4S_OUT	both	where to put the packed data and the results
L4S_SMOKE	both	1 for the quick check
6.5 Outputs

Results go to runs_v2/ by default.

Benchmark: deep_runs.csv, all_runs.csv, summary.csv, random_split_inflation.csv, and figures under figures/.
RTP-Net: rtp_runs.csv, rtp_tta_ensemble.csv, rtp_vs_benchmark_summary.csv, rtp_paired_vs_smallunet.csv, and figures including rtp_predictions.png.
Every run folder stores its best checkpoint and a fingerprint of the model and loss. The code refuses to resume a run under a name whose model or loss has since changed.
7. Results

Test set, spatially blocked split, mean over 3 seeds. F1, IoU, precision and recall are for the landslide class.

7.1 Reference points
Method	Test F1
B0 all-zero	0.000
B1 NDVI + slope rule	0.193
B2 pixel random forest	0.511
7.2 Deep models
Model	Params	F1 (mean ± SD)	IoU	Precision	Recall	AP
Small U-Net (BCE + Dice)	1.95M	0.7251 ± 0.0058	0.569	0.762	0.692	0.802
Attention U-Net	2.02M	0.7231 ± 0.0018	0.566	0.748	0.701	0.801
ResUNet	2.06M	0.7229 ± 0.0085	0.566	0.745	0.702	0.800
Small U-Net, 0.62M	0.62M	0.7215 ± 0.0056	0.564	0.759	0.688	0.796
RTP-Net V2 (ours)	0.54M	0.7150 ± 0.0052	0.556	0.761	0.674	0.792
DeepLabV3+	2.43M	0.7135 ± 0.0096	0.555	0.751	0.680	0.783
Small U-Net + RTP loss	1.95M	0.7020 ± 0.0059	0.541	0.718	0.687	0.779

Seed standard deviation is between about 0.002 and 0.019, so gaps smaller than roughly 0.01 should be read as noise.

7.3 Paired comparison against the plain U-Net

Same split, same seeds, so the difference can be computed per seed.

Compared with	Mean difference in F1	Seeds where RTP-Net V2 is ahead
Small U-Net (1.95M)	-0.0100 ± 0.0045	0 of 3
Small U-Net (0.62M, size matched)	-0.0065 ± 0.0021	0 of 3

RTP-Net V2 is slightly behind in both cases. It reaches this with fewer parameters, but the extra components did not buy accuracy.

7.4 Beyond F1
Model	Empty-tile false positives	Object recall under 50 px	Object recall over 1000 px
U-Net family	0.166 to 0.180	0.424 to 0.431	0.838 to 0.886
RTP-Net V2	0.149	0.414	0.819

RTP-Net V2 is quieter on tiles with no landslide and similar on small objects, but weaker on the largest ones.

7.5 Test-time augmentation and ensembling (RTP-Net only)

Test-time augmentation gives 0.7195, a 3-seed ensemble gives 0.7170, and both together give 0.7213. These were not applied to the baselines, so they are not part of the comparison above.

7.6 Diagnostics (validation set)
Terrain ablation: validation F1 falls from 0.768 to 0.599 (a drop of 0.170) when the terrain input is zeroed at inference. Per seed the drops are 0.162, 0.169 and 0.178. This tests dependence at inference, not a retrained model without terrain.
Fusion gates differ by seed: the stage 4 optical weight is 0.82, 0.03 and 0.45 across seeds, so the same architecture routes optical and terrain features differently on different runs.
Prototype collapse: the three foreground prototypes are near-duplicates.
8. Notes on the evaluation
The random-split comparison exists only to measure how much a leaky split inflates scores. Reported numbers come from the blocked split.
Early stopping and checkpoint selection use validation F1 at threshold 0.5. The test set is not used for any model or threshold choice. Diagnostics and prediction figures use the validation set.
The official ValidData and TestData folders are not used, as explained in section 3.2.
9. Citation and licence

If you use the data, please cite the dataset papers:

O. Ghorbanzadeh, Y. Xu, P. Ghamisi, M. Kopp and D. Kreil, "Landslide4Sense: Reference Benchmark Data and Deep Learning Models for Landslide Detection," IEEE Transactions on Geoscience and Remote Sensing, vol. 60, 2022.
O. Ghorbanzadeh et al., "The Outcome of the 2022 Landslide4Sense Competition: Advanced Landslide Detection from Multisource Satellite Imagery," IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, vol. 15, pp. 9927 to 9942, 2022.

The dataset is released under CC BY 4.0 on Zenodo (DOI 10.5281/zenodo.10463239).
