# Demo interface

Gradio interface that accepts a tweet text and an image and returns the
sarcasm prediction (probability and label), the OCR text detected in the
image, and the five predicted image attributes.

## Model files

No weights are committed. Place the files below under `demo/artifacts/`
(or point `DEMO_ARTIFACTS` to another directory):

```
demo/artifacts/
  best_model_seed_42.pth          # final HFM checkpoint (model_state_dict)
  words/vocab                     # tweet word vocabulary (pickle)
  words/vector                    # tweet word embeddings (GloVe text)
  ExtractWords/vocab              # attribute vocabulary (pickle)
  ExtractWords/vector             # attribute embeddings (GloVe text)
  finetuned_resnet50v2.pt         # timm resnetv2_50.a1h_in1k spatial encoder
  resnet101_coco.pt               # ResNet-101 COCO attribute predictor
```

Set `DEMO_SEED` to use a different seed checkpoint (default `42`).

## Run

Use Python 3.13 (pinned in `.python-version`; PaddlePaddle has no Python 3.14
wheels).

```bash
pip install -r requirements.txt
python demo/app.py
```

PaddleOCR downloads its English recognition model on first run if it is not
already cached. `paddlepaddle` in `requirements.txt` is the CPU build; on a
CUDA environment install the matching `paddlepaddle-gpu` wheel instead (see
`fusion_ocr/save-image-ocr.ipynb`). A GPU is used when available, otherwise CPU.
