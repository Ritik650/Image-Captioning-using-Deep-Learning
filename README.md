<p align="center">
  <img src="./image-captioning-banner.svg" alt="Image Captioning using Deep Learning" width="100%"/>
</p>

# Image Captioning using Deep Learning

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://roco-captioner.streamlit.app/)
![Status: work in progress](https://img.shields.io/badge/status-work%20in%20progress-orange?style=flat-square)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![BLEU-4](https://img.shields.io/badge/BLEU--4-0.078-1baf7a?style=flat-square)
![METEOR](https://img.shields.io/badge/METEOR-0.106-1baf7a?style=flat-square)
![ROUGE-L](https://img.shields.io/badge/ROUGE--L-0.232-1baf7a?style=flat-square)
![CIDEr](https://img.shields.io/badge/CIDEr-0.488-1baf7a?style=flat-square)

**Live demo: [roco-captioner.streamlit.app](https://roco-captioner.streamlit.app/)**. Upload a radiology image or an everyday photo and get a caption.

> **Status: work in progress.** The system below is working and evaluated, and I am still improving it. See the [Roadmap](#roadmap).

## Overview

This project generates captions for radiology images from the **ROCO** (Radiology Objects in COntext) dataset, and ships a **Streamlit app** that captions any image.

- **Radiology system.** Frozen CLIP ViT-L/14 and DINOv2 encoders turn each image into visual tokens. Four Transformer decoders, two of them reading the captions of the most similar training images, propose captions. The captions of those similar training images are added as further candidates. A LightGBM reranker, trained on the validation split, picks the final caption.
- **Any other image.** The app first checks whether an upload looks like a medical scan. Photos, drawings and screenshots go to BLIP-large, a general-domain captioner pretrained by Salesforce, because the ROCO decoders only know radiology vocabulary.

Every number below comes from running the code in `src/` on the official ROCO test split.

## Table of Contents

- [Results](#results)
- [How it works](#how-it-works)
- [Streamlit app](#streamlit-app)
- [Qualitative examples](#qualitative-examples)
- [What did not help](#what-did-not-help)
- [Reproducing the results](#reproducing-the-results)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [License](#license)

## Results

**ROCO radiology test split:** 8,176 images, one reference caption each.

All design choices, hyper-parameters and the reranker itself were fitted on the validation split (8,175 images). Each test row was computed once.

| System | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR | ROUGE-L | CIDEr |
|---|---|---|---|---|---|---|---|
| Retrieval: caption of the most similar training image (CLIP) | 0.189 | 0.112 | 0.077 | 0.059 | 0.081 | 0.164 | 0.336 |
| Retrieval with the CLIP + DINOv2 blended embedding | 0.202 | 0.124 | 0.088 | 0.068 | 0.088 | 0.178 | 0.410 |
| Transformer decoder on CLIP features, beam search | 0.197 | 0.112 | 0.063 | 0.037 | 0.084 | 0.198 | 0.214 |
| Retrieval-augmented decoder on CLIP features | 0.188 | 0.107 | 0.060 | 0.035 | 0.083 | 0.197 | 0.222 |
| Decoder on CLIP + DINOv2 features | 0.196 | 0.112 | 0.063 | 0.037 | 0.087 | 0.200 | 0.230 |
| Retrieval-augmented decoder on CLIP + DINOv2 features | 0.198 | 0.113 | 0.064 | 0.037 | 0.087 | 0.202 | 0.229 |
| Previous system: 2 decoders + retrieved captions, consensus reranking | 0.211 | 0.129 | 0.087 | 0.065 | 0.092 | 0.194 | 0.373 |
| **Final (best): 4 decoders + retrieved captions, learned reranker** | 0.228 | 0.148 | 0.103 | 0.078 | **0.106** | **0.232** | **0.488** |
| **Final (fast): 1 decoder + retrieved captions, learned reranker** | **0.233** | **0.150** | **0.104** | **0.078** | 0.105 | 0.230 | 0.481 |

Compared with the previous system, the final system improves every metric on test: CIDEr +31%, BLEU-4 +20%, METEOR +15% and ROUGE-L +20%. On validation, with out-of-fold reranker predictions, it scores BLEU-4 0.082, METEOR 0.110, ROUGE-L 0.236 and CIDEr 0.514. The fast variant uses only the strongest decoder and scores almost the same at a quarter of the decoding cost, so it is the app's default on CPU.

Each row has a config in [`configs/`](configs), and its metrics are in [`results/`](results). That folder also holds the final systems' test predictions (`preds_test_ltr.csv`, `preds_test_ltr_fast.csv`). The table is generated from those files by `src/write_readme_tables.py`.

**How the metrics are computed.**
- **Normalization:** captions are lower-cased and punctuation is removed; hyphenated terms such as `t2-weighted` are kept. There is no stemming and no stop-word removal.
- **Toolkit:** scores come from the standard COCO caption toolkit ([`pycocoevalcap`](https://github.com/salaniz/pycocoevalcap)): corpus BLEU-1 to BLEU-4, METEOR 1.5 (Java), ROUGE-L and CIDEr-D.
- **NLTK METEOR:** the original notebooks used NLTK's METEOR implementation, which gives higher values. For the final system it is 0.209 on test.

**Why the numbers are low.** ROCO captions are long (20 words on average), highly specific ("…in a 45-year-old man after the second cycle of chemotherapy") and have a single reference each. Absolute n-gram scores are therefore much lower than on everyday-photo benchmarks with five references per image. Scores are not percentages of a perfect 1.0. Even an oracle that sees the reference and picks the best of the ~48 candidates for every validation image only reaches BLEU-4 0.148 and ROUGE-L 0.358. The useful comparison is between rows of the table.

**Why retrieval helps so much.** ROCO is split at the level of individual figures, so sibling sub-figures from the same article can end up in train and test with identical or near-identical captions. 2.2% of validation captions occur verbatim in the training set. An image encoder that recognizes "same patient, same scan" finds more of these siblings: blending CLIP with the self-supervised DINOv2 lifts the retrieval baseline from CIDEr 0.336 to 0.410. The final system only ever uses training images and training captions. On test it outputs a retrieved training caption for 33% of images and a generated caption for the rest. The reranker learns when a neighbour is close enough to copy.

### About the numbers in earlier versions of this README

Earlier versions of this README listed **BLEU 0.65, ROUGE 0.58 and METEOR 0.60**. Those numbers were not produced by the code in this repository:

- The training cells in the notebooks fit models to random tensors (`np.random.rand(...)`) and random token labels, or to a two-image toy dictionary.
- "Model 3" used random vectors as image features.
- No notebook generated a caption from an image.
- The only metric cell scored four hand-written paraphrases of ground-truth captions: corpus BLEU 0.113, NLTK METEOR 0.548, and ROUGE was never computed.

The table above replaces those numbers with measured results.

## How it works

```mermaid
graph LR
    Img["Image"] --> Enc["CLIP ViT-L/14 + DINOv2-base<br/>(frozen)"]
    Enc --> Route{"Radiology?<br/>CLIP prompts +<br/>nearest-neighbour similarity"}
    Route -->|"no"| BLIP["BLIP-large<br/>general captioner"]
    Route -->|"yes"| KNN["k-NN over 65k<br/>training images"]
    Enc -->|"CLS + 4x4 grid tokens"| Dec["4 Transformer decoders<br/>beam search, n-best lists"]
    KNN -->|"captions of the 4<br/>nearest neighbours"| Dec
    KNN -->|"neighbour captions<br/>as candidates"| LTR["LightGBM reranker<br/>~90 features per candidate"]
    Dec --> LTR
    LTR --> Cap["Caption"]
    BLIP --> Cap
```

1. **Image encoders.** Two frozen encoders process each image, padded to a square at 224 px.
   - *OpenAI CLIP ViT-L/14* gives the CLS token plus a 4×4 average-pooled grid of patch tokens from its penultimate layer, and a projected image embedding.
   - *Meta DINOv2-base* gives the same token layout from its last layer.

   Biomedical CLIP variants are deliberately not used: they were pre-trained on PubMed Central figure/caption pairs, which overlap with the ROCO test set and would leak into the scores. DINOv2 is trained on images only, so it cannot have memorized any caption.
2. **Retrieval.** Image similarity is a weighted blend of three cosine similarities: the CLIP embedding (0.5), the CLIP mean patch token (0.25) and the DINOv2 mean patch token (0.5). It is computed as a single dot product over concatenated, weighted vectors (`src/fuse_embeddings.py`). During training, neighbours are found leave-one-out, so an image never sees its own caption.
3. **Decoders.** Each decoder is a 6-layer Transformer (d=512, 8 heads, tied embeddings, about 38M parameters) that cross-attends to the visual tokens. The retrieval-augmented ones also attend to the tokens of the 4 nearest training captions, as in SmallCap (Ramos et al., 2023). Training uses cross-entropy with label smoothing 0.1, AdamW and a cosine schedule. The four decoders combine the two inputs: CLIP alone or CLIP + DINOv2, each with and without retrieval.
4. **Candidates.** Every decoder runs beam search with three settings (beam 3 and 5, length penalty 1.0 and 0.5), keeping 5 hypotheses each. The captions of the 8 nearest training images under each retrieval embedding are added. That gives about 48 candidates per image.
5. **Learned reranker** (`src/ltr.py`). Each candidate gets about 90 features:
   - *Neighbour agreement:* TF-IDF n-gram agreement with the captions of the 100 most similar training images, at several softmax temperatures and for both retrieval embeddings; how much neighbour weight sits on exact copies of the candidate; its retrieval rank and similarity.
   - *Decoder scores:* beam scores and ranks, and forced-decoding log-probabilities under every decoder.
   - *Caption statistics:* length and frequency in the training set.

   A LightGBM regressor is trained on the validation split to predict each candidate's sentence-level CIDEr-D + 2·ROUGE-L + 4·BLEU against the reference, and the top-scoring candidate is returned. Validation numbers use 5-fold out-of-fold predictions grouped by image; the final model is fitted on all validation images.

## Streamlit app

Try it at **[roco-captioner.streamlit.app](https://roco-captioner.streamlit.app/)**. [`streamlit_app.py`](streamlit_app.py) captions uploaded images or built-in examples. For each image it shows:
- the detected image type, radiology or general photo, which you can override;
- the chosen caption and whether it was generated or copied from a similar training case;
- the other candidates with their reranker scores;
- the most similar training images with their captions.

The layout and the teal and slate theme come from a design generated with Google Stitch, rebuilt with native Streamlit components (`.streamlit/config.toml`).

- **Routing.** CLIP zero-shot prompts ("an x-ray image", "a CT scan" vs "a photo of an animal", "a screenshot", …) are combined with the similarity to the nearest ROCO training image. In our checks, every COCO photo scored at most 0.71 on that similarity, while 99% of ROCO validation images scored above 0.78.
- **General photos** are captioned by [BLIP-large](https://huggingface.co/Salesforce/blip-image-captioning-large) (BSD-3-Clause). It uses int8 dynamic quantization on CPU and the prompt "a picture of", which the app strips from the output.
- **Fast vs best.** *Fast* (the default) runs one decoder and takes about 11 s per image on 2 CPU threads. *Best* runs all four and takes about 35 s. Both are the systems in the table above. The app runs exactly the evaluated pipeline: on a random sample of test images it reproduced the evaluated caption for 87% (best) and 75% (fast) of them. The rest are near-ties that flip under different CPU and GPU numerics.
- **Memory.** On CPU the frozen encoders keep fp16 weights and compute in fp32. Training embeddings and thumbnails are memory-mapped, and decoders load on first use. int8 quantization of the encoders was tried and rejected because it changed the reranker's choices.

### Run it locally

```bash
pip install -r requirements.txt            # CPU PyTorch + Streamlit; see requirements-train.txt for training
python src/export_bundle.py --out bundle   # after training: packs models, embeddings and rerankers (~2.6 GB)
streamlit run streamlit_app.py
```

Without training anything yourself, point the app at a published bundle instead: `CAPTIONER_BUNDLE_REPO=<user>/roco-captioner streamlit run streamlit_app.py`. The app runs on CPU by default; set `CAPTIONER_DEVICE=cuda` to use a GPU.

The same bundle powers the command line: `python src/predict.py image.jpg [--mode radiology|general] [--json]`.

### Deploy on Streamlit Community Cloud

1. Upload the bundle to a Hugging Face model repository, for example `hf upload <user>/roco-captioner bundle . --repo-type model`. The exporter writes a model card for it.
2. Push this repository to GitHub, then create an app at [share.streamlit.io](https://share.streamlit.io) with `streamlit_app.py` as the entry point and Python 3.12.
3. In the app's *Secrets*, set `CAPTIONER_BUNDLE_REPO = "<user>/roco-captioner"`. If that repository is private, also add `HF_TOKEN = "<a read token from huggingface.co/settings/tokens>"`. On first start the app downloads the bundle, about 2.5 GB, which takes a minute or two. `packages.txt` installs the OpenMP runtime that LightGBM needs on Linux.

Community Cloud apps get roughly 2.7 GB of memory at most. The fast radiology path plus BLIP fits within that. Heavy use of *Best* mode together with general photos can exceed it; in that case set `CAPTIONER_LOW_MEMORY=1`, which stores the decoders in fp16 and is about 40% slower.

## Qualitative examples

Six test images, drawn at random with a fixed seed (not cherry-picked), showing the final system's output against the ground truth:

![Qualitative examples](assets/examples.png)

The captions usually get the modality, view and body region right, for example "anteroposterior radiograph of the … shoulder", "magnetic resonance cholangiopancreatography" or "postoperative lateral radiograph". The specific finding is often wrong. The model describes what such an image typically shows, not what this patient has.

## What did not help

These were all measured on the validation split:

- **Self-critical sequence training (SCST)** with a CIDEr-D reward, using either sampled captions or the beam n-best list as candidates. It lowered validation CIDEr in both settings and made captions progressively shorter, which in turn lowered BLEU. With a single long reference per image, the reward favours short, safe captions.
- **Longer cross-entropy training.** Validation loss reaches its minimum after 7–9 epochs, and further epochs overfit.
- **A large length penalty** (α ≥ 1.5). Beam search then degenerates into maximum-length, repetitive captions.
- **DINOv2-large instead of DINOv2-base.** Retrieval CIDEr was 0.443 vs 0.437, within noise, for four times the size.
- **The DINOv2 CLS token** for retrieval: the mean patch token is clearly better (0.365 vs 0.321 alone).
- **LambdaRank instead of regression** for the reranker: CIDEr 0.477 vs 0.500. Within-image relative features did not help either (+0.003, within noise).
- **More decoders beyond one** add little: one decoder reaches 0.508 validation CIDEr, two 0.511, four 0.514.
- **int8 quantization of the frozen encoders** for CPU deployment. It shifts the image similarities enough to change most of the reranker's choices.

## Reproducing the results

Timings are for a laptop RTX 3050 with 4 GB of VRAM. METEOR needs Java 8 or newer on the `PATH`.

```bash
git clone https://github.com/Ritik650/Image-Captioning-using-Deep-Learning.git
cd Image-Captioning-using-Deep-Learning
pip install -r requirements-train.txt   # install the CUDA build of PyTorch first

# 1. Data: ROCO radiology from the HuggingFace mirror eltorio/ROCO-radiology, one shard at a time
#    (~13 GB transferred, ~1.5 GB kept: images resized to 256 px) -> data/roco/
python src/prepare_data.py

# 2. Frozen features (~20 min each), retrieval embeddings and nearest training neighbours
python src/extract_features.py --model openai/clip-vit-large-patch14
python src/extract_features.py --arch dinov2 --model facebook/dinov2-base --out data/features/dinov2-b14
python src/grid_mean_embedding.py --feats data/features/clip-l14
python src/fuse_embeddings.py --out data/features/fusedB --parts data/features/clip-l14/emb:0.5 \
    data/features/clip-l14/embp:0.25 data/features/dinov2-b14/embp:0.5
python src/build_neighbors.py --feats data/features/clip-l14
python src/build_neighbors.py --feats data/features/fusedB

# 3. Four decoders (150-320 s per epoch). The best epoch on validation is kept.
#    The first run peaks around epoch 9; the reported checkpoint comes from a run stopped after epoch 11.
python src/train.py --out runs/clip_l14 --epochs 20
python src/train.py --out runs/clip_l14_ret4 --epochs 10 --n_ret 4 --ret_len 32 --ret_drop 0.1
python src/train.py --out runs/cd_ret4 --feats data/features/clip-l14 data/features/dinov2-b14 \
    --nn_dir data/features/fusedB --epochs 10 --n_ret 4 --ret_len 32 --ret_drop 0.1
python src/train.py --out runs/cd_plain --feats data/features/clip-l14 data/features/dinov2-b14 --epochs 11

# 4. Candidates + features for validation and test (decodes every n-best list; ~40 min),
#    out-of-fold validation metrics, then one test evaluation per variant
python src/ltr.py --config configs/ltr.json --build validation test
python src/ltr.py --config configs/ltr.json --cv --fit --split test
python src/ltr.py --config configs/ltr.json --keep_runs 0 --name ltr_fast --cv --fit --split test

# 5. Package for the app / predict.py, then run the app
python src/export_bundle.py --out bundle
streamlit run streamlit_app.py
```

The other rows of the results table can be reproduced with `python src/evaluate.py --config configs/<name>.json --split test`. `src/tune_decoding.py` reproduces the previous system's configuration. To regenerate the example figure, run `python src/make_examples.py`.

## Repository layout

| Path | Contents |
|---|---|
| `streamlit_app.py`, `.streamlit/config.toml`, `app/examples/`, `packages.txt` | Streamlit app, its theme, example images, system package for deployment |
| `src/prepare_data.py` | Downloads ROCO radiology, resizes images, writes `data/roco/{train,validation,test}.csv` |
| `src/extract_features.py`, `src/grid_mean_embedding.py`, `src/fuse_embeddings.py`, `src/build_neighbors.py` | Frozen CLIP / DINOv2 features, retrieval embeddings and nearest-neighbour lists |
| `src/model.py`, `src/train.py` | Retrieval-augmented Transformer captioner with KV-cached beam search; cross-entropy training |
| `src/ltr.py` | Candidate generation, ~90 reranking features, LightGBM reranker (the final system) |
| `src/captioner.py`, `src/export_bundle.py`, `src/predict.py` | Inference on new images (routing, radiology system, BLIP), bundle export, command line |
| `src/evaluate.py`, `src/retrieval.py`, `src/metrics.py` | Decoding, retrieval, consensus reranking (previous system), COCO metrics |
| `src/tune_decoding.py`, `src/scst.py`, `src/cider.py` | Tuning of the previous system; self-critical training (tried, see [What did not help](#what-did-not-help)) |
| `configs/`, `results/`, `assets/` | Evaluated configurations, test metrics and predictions, figures |
| `Data Preprocessing/`, `Model Training/`, `Model evaluation/`, `Final project/` | The original exploratory notebooks, kept for reference (see the note under [Results](#results)) |
| `Presentation and Documentation/` | Original internship presentation and report |

`data/`, `runs/` and `bundle/` (dataset, features, checkpoints and the exported bundle) are not tracked by git.

## Limitations

- The captions are **not suitable for clinical use**. They are often fluent but factually wrong about the specific finding.
- The image encoders are frozen and general-domain. Fine-tuning them, or using a domain encoder that was verifiably not trained on ROCO's test images, would likely help but needs more GPU memory.
- A large part of the CIDEr score comes from retrieving the captions of near-duplicate sibling figures in the training set, which reflects how ROCO is split. Expect lower scores on images from sources unrelated to PubMed Central.
- Captions of radiology images not drawn from the literature, such as a scan from a hospital PACS, will read like figure captions from papers, because that is all the model has seen.

## Roadmap

This project is still under active development. Planned next steps, roughly in order of expected benefit:

- [ ] **Fine-tune the image encoders on ROCO** with a free 16 GB cloud GPU (Kaggle or Colab). Contrastive fine-tuning of CLIP on the training image/caption pairs should give better retrieval, better decoder inputs, and an image-caption matching score for the reranker. The estimated gain is 5–15% relative, for example CIDEr from 0.49 to 0.51–0.56.
- [ ] **A caption decoder initialised from a biomedical language model**, for more fluent and more specific medical wording.
- [ ] **Faster CPU inference** for the app: share beam searches across length penalties and batch the decoders, so that *Best* mode runs closer to *Fast* mode's speed.
- [ ] **Evaluation on radiology images from outside PubMed Central**, to measure how well the system transfers beyond ROCO.
- [x] Learned reranker over decoders and retrieved captions; CLIP + DINOv2 retrieval.
- [x] Streamlit app with automatic routing between the radiology system and a general-photo captioner.

Every change is measured on the validation split first, and the test split is scored once per final system.

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details. ROCO images and captions come from the PubMed Central Open Access subset and keep the licenses of their source articles. CLIP (MIT), DINOv2 (Apache-2.0) and BLIP (BSD-3-Clause) keep their own licenses. The example photos in `app/examples/` are COCO val2017 images (Flickr, see the COCO license annotations).
