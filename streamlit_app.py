"""Image captioning studio: caption radiology images (ROCO-trained system) and everyday photos.

    streamlit run streamlit_app.py

The models are loaded from an exported bundle (src/export_bundle.py): a local folder given by
CAPTIONER_BUNDLE (default ./bundle) or, if that does not exist, a Hugging Face Hub repository given
by CAPTIONER_BUNDLE_REPO.
"""
import io
import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
EXAMPLES = ROOT / "app" / "examples"
METRICS_FILES = {"best": ROOT / "results" / "metrics_test_ltr.json", "fast": ROOT / "results" / "metrics_test_ltr_fast.json"}
DEFAULT_BUNDLE_REPO = os.environ.get("CAPTIONER_BUNDLE_REPO", "")

st.set_page_config(page_title="Image captioning studio", page_icon=":material/radiology:", layout="wide")


# ---------------------------------------------------------------------------- resources
@st.cache_resource(show_spinner="Downloading the models. The first start fetches about 2.5 GB and takes a minute or two.")
def bundle_dir() -> Path:
    """CAPTIONER_BUNDLE if set; else the Hub repository CAPTIONER_BUNDLE_REPO, synced into ./bundle on every start
    (only changed files are downloaded, so an updated bundle is picked up by a reboot); else ./bundle."""
    if "CAPTIONER_BUNDLE" in os.environ:
        return Path(os.environ["CAPTIONER_BUNDLE"])
    bundle = ROOT / "bundle"
    if DEFAULT_BUNDLE_REPO:
        from huggingface_hub import snapshot_download

        try:
            return Path(snapshot_download(DEFAULT_BUNDLE_REPO, local_dir=bundle))
        except Exception:  # noqa: BLE001 - Hub unreachable: fall back to the last downloaded copy
            if not (bundle / "system.json").exists():
                raise
    if not (bundle / "system.json").exists():
        raise FileNotFoundError(f"No model bundle at {bundle} and CAPTIONER_BUNDLE_REPO is not set.")
    return bundle


@st.cache_data
def system_info() -> dict:
    """The bundle's system.json without the bulky parts (vocabularies), for the page text and metrics."""
    cfg = json.loads((bundle_dir() / "system.json").read_text())
    return {"description": cfg.get("description", ""), "finetuned": "clipft" in cfg,
            "variants": {v: {"n_decoders": len(s["decoders"]), "test_metrics": s.get("test_metrics")}
                         for v, s in cfg["variants"].items()}}


@st.cache_resource(show_spinner="Loading the models.")
def load_captioner():
    from captioner import Captioner

    bundle = bundle_dir()
    low_memory = os.environ.get("CAPTIONER_LOW_MEMORY", "0") == "1"
    # keep only the radiology decoders or the general-photo captioner in memory at a time (Community Cloud's limit)
    swap_heads = os.environ.get("CAPTIONER_SWAP_HEADS", "1") == "1"
    return Captioner(bundle, device=os.environ.get("CAPTIONER_DEVICE", "cpu"), low_memory=low_memory,
                     swap_heads=swap_heads)


@st.cache_data(max_entries=64, show_spinner=False)
def run_caption(image_bytes: bytes, mode: str, variant: str) -> dict:
    return load_captioner().caption(Image.open(io.BytesIO(image_bytes)), mode=mode, variant=variant)


@st.cache_data
def load_examples() -> list[dict]:
    return json.loads((EXAMPLES / "examples.json").read_text())


@st.cache_data
def load_metrics(variant: str) -> dict | None:
    """Test metrics stored in the bundle (newer bundles), else the repository's results files."""
    m = system_info()["variants"].get(variant, {}).get("test_metrics")
    if m:
        return m
    f = METRICS_FILES[variant]
    return json.loads(f.read_text())["metrics"] if f.exists() else None


def sentence(text: str) -> str:
    text = text.strip()
    return text[:1].upper() + text[1:] if text else text


# ---------------------------------------------------------------------------- state
if "source" not in st.session_state:
    st.session_state.source = "example"


def use_upload():
    st.session_state.source = "upload"


def use_example():
    st.session_state.source = "example"


# ---------------------------------------------------------------------------- header
head_l, head_r = st.columns([3, 2], vertical_alignment="bottom")
with head_l:
    st.title("Image captioning studio", icon=":material/radiology:")
    st.badge("Work in progress", icon=":material/construction:", color="orange",
             help="The system is evaluated and working, and still being improved.")
    info = system_info()
    st.caption(("CLIP ViT-L/14 (original and fine-tuned on ROCO) + DINOv2 features, retrieval-augmented Transformer "
                "decoders and a learned reranker with image-caption matching, trained on ROCO radiology. "
                if info["finetuned"] else
                "CLIP ViT-L/14 + DINOv2 features, retrieval-augmented Transformer decoders and a learned reranker, "
                "trained on ROCO radiology. ")
               + "Everyday photos are captioned by BLIP-large.")
with head_r:
    with st.container(horizontal=True, horizontal_alignment="right"):
        mode_label = st.segmented_control(
            "Image type", ["Auto", "Radiology", "General photo"], default="Auto", required=True, key="mode",
            help="Auto picks the radiology model when the image looks like a medical scan.")
        quality = st.segmented_control(
            "Radiology model", ["Fast", "Best"], default="Fast", required=True, key="variant",
            help=f"Fast: one decoder. Best: {info['variants']['best']['n_decoders']} decoders, slower, slightly "
                 "higher test scores. Both use the same learned reranker design. On a small CPU an image takes "
                 "roughly 10 to 40 seconds.")
mode = {"Auto": "auto", "Radiology": "radiology", "General photo": "general"}[mode_label]
variant = quality.lower()

left, right = st.columns([2, 3], gap="large")

# ---------------------------------------------------------------------------- input
examples = load_examples()
labels = [e["label"] for e in examples]
with left:
    with st.container(border=True):
        upload = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp", "bmp"],
                                  key="upload", on_change=use_upload)
        choice = st.pills("Or try an example", labels, default=labels[0], key="example", on_change=use_example)

    image_bytes, image_name = None, None
    if upload is not None and (st.session_state.source == "upload" or choice is None):
        image_bytes, image_name = upload.getvalue(), upload.name
    elif choice is not None:
        ex = examples[labels.index(choice)]
        image_bytes, image_name = (EXAMPLES / ex["file"]).read_bytes(), ex["label"]
        st.caption(f"Example source: {ex['source']}")

    if image_bytes is not None:
        try:
            preview = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception:  # noqa: BLE001 - any unreadable upload
            st.error("This file could not be read as an image.", icon=":material/broken_image:")
            image_bytes = None
        else:
            st.image(preview, caption=image_name, width="stretch", alt=f"Input image: {image_name}")

# ---------------------------------------------------------------------------- results
with right:
    if image_bytes is None:
        st.info("Upload an image or pick an example to get a caption.", icon=":material/upload:")
    else:
        try:
            with st.spinner("Captioning... (Best mode on a small CPU can take about half a minute)"
                            if variant == "best" else "Captioning..."):
                res = run_caption(image_bytes, mode, variant)
        except Exception as e:  # noqa: BLE001 - show model-loading / inference problems in the UI
            st.error(f"Captioning failed: {e}", icon=":material/error:")
            st.stop()

        radiology = res["domain"] == "radiology"
        with st.container(horizontal=True, vertical_alignment="center"):
            if radiology:
                st.badge("Radiology image", icon=":material/radiology:", color="green")
            else:
                st.badge("General photo", icon=":material/photo_camera:", color="blue")
            forced = mode != "auto" and res["auto_domain"] != res["domain"]
            st.caption(("Set by the mode selector · " if forced else "")
                       + f"Similarity to the nearest ROCO training image {res['top1_train_similarity']:.2f}"
                       + f" · radiology prompt score {res['p_radiology_prompt']:.0%}")

        with st.container(border=True):
            st.subheader("Caption", icon=":material/notes:")
            st.markdown(f"#### {sentence(res['display'])}")
            if res["source"] == "generated":
                st.badge("Generated by the decoders", icon=":material/auto_awesome:", color="primary")
            elif res["source"] == "retrieved":
                st.badge("Caption of a similar training case", icon=":material/content_copy:", color="orange",
                         help="The reranker judged that a training image is so similar that its caption fits best.")
            else:
                st.badge("BLIP-large (general-domain model)", icon=":material/photo_camera:", color="blue")
            if radiology:
                st.caption("Research demo, not for clinical use. Captions describe what similar figures in the "
                           "literature say, which is often not what this particular image shows.")

        if radiology and res["candidates"]:
            with st.container(border=True):
                st.subheader("Other candidates", icon=":material/format_list_numbered:")
                cands = pd.DataFrame(res["candidates"][1:])
                lo, hi = min(c["score"] for c in res["candidates"]), max(c["score"] for c in res["candidates"])
                cands["score"] = (cands["score"] - lo) / max(hi - lo, 1e-9)
                cands["caption"] = cands["display"].map(sentence)
                st.dataframe(
                    cands[["caption", "source", "score"]], hide_index=True,
                    column_config={
                        "caption": st.column_config.TextColumn("Caption", width="large"),
                        "source": st.column_config.TextColumn("Source", width="small"),
                        "score": st.column_config.ProgressColumn("Reranker score", min_value=0.0, max_value=1.0,
                                                                 format="%.2f", width="small"),
                    },
                    alt="Alternative captions ranked by the learned reranker")

            with st.container(border=True):
                st.subheader("Most similar training images", icon=":material/image_search:")
                cap = load_captioner()
                cols = st.columns(len(res["neighbours"]))
                for col, nb in zip(cols, res["neighbours"]):
                    with col:
                        thumb = cap.thumbnail(nb["train_index"])
                        if thumb is not None:
                            st.image(thumb, width="stretch", alt=f"Training image {nb['image_id']}")
                        st.caption(f"**{nb['similarity']:.0%} similar** · {nb['image_id']}")
                        text = nb["caption"]
                        st.caption(text if len(text) <= 160 else text[:157] + "...")

# ---------------------------------------------------------------------------- metrics
m = load_metrics(variant)
if m:
    st.subheader(f"Radiology model performance on the ROCO test set ({quality.lower()} model)",
                 icon=":material/monitoring:")
    with st.container(horizontal=True):
        st.metric("BLEU-4", f"{m['BLEU-4']:.3f}", border=True, help="4-gram precision against the reference caption")
        st.metric("METEOR", f"{m['METEOR']:.3f}", border=True, help="Unigram matching with stemming and synonyms")
        st.metric("ROUGE-L", f"{m['ROUGE-L']:.3f}", border=True, help="Longest common subsequence F-score")
        st.metric("CIDEr", f"{m['CIDEr']:.3f}", border=True, help="TF-IDF weighted n-gram consensus (CIDEr-D)")
    st.caption("8,176 test images with one reference caption each, standard COCO caption toolkit. "
               "Research demo: not for clinical use.")
