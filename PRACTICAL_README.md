# Practical Project


## Problem and intended users

Binary sarcasm detection on tweets asks whether a post is sarcastic. The
meaning often depends on the relation between the tweet and its image: a
caption such as "great weather" may be sarcastic over a photograph of a storm.
Potential users are social media analysts and content moderation or
sentiment monitoring teams that already receive the tweet text and the attached
image and need to flag sarcastic posts before downstream sentiment analysis or
moderation misreads them.

The information available in deployment is the same as in the dataset: the tweet text, the image, the text printed
in the image (OCR), and predicted visual attribute words. The useful signal is
positive class F1 on the held out, manually checked test split, including rows
where the image contains no readable OCR text.

## Contribution

The start point is the hierarchical fusion model (HFM) of Cai et al. (ACL
2019), which fuses tweet text, regional image features, and five predicted
image attribute words. The contribution is to add text extracted from the
image by OCR as an explicit fourth modality inside that hierarchical fusion:

- **What is unresolved in the closest alternatives.** HFM and its concatenation
  controls read the tweet, region features, and five automatically predicted
  attributes. Words that appear *in* the image (meme captions, signs, overlays)
  are not represented explicitly, and the attribute predictor can describe the
  scene while missing the exact wording that creates the joke.
- **What this project adds.** A PaddleOCR pass over the MMSD images produces an
  OCR token sequence per image. It is embedded with the shared tweet word
  vocabulary, used as one of the four modalities in HFM, and masked out of
  attention and the modality softmax when an image has no detected text (about
  a quarter of rows).
- **Why multimodality is needed.** Sarcasm can come from a contrast between the
  tweet and the text in the image, between the text and the visual scene, or
  from the image attributes alone. OCR alone cannot tell whether the embedded
  words agree with the tweet; regional features ground the visual context;
  attributes summarise the image; the tweet carries the author's wording. The
  fusion learns how much each source contributes per example.
- **How it is tested.** Three seeds (42, 43, 44) against a text only baseline,
  concatenation baselines, and HFM with COCO attributes, plus a test time OCR
  ablation on the trained final model.

### Comparison Table 

| Model | Text | Image regions | OCR text | Image attributes | Fusion | Test F1 (%) |
| --- | :-: | :-: | :-: | :-: | --- | --- |
| Text only BiLSTM | ✓ | | | | — | 78.38 ± 0.36 |
| Concat2 (fine tuned image) | ✓ | ✓ | | | concatenation | 79.72 ± 0.90 |
| Concat3 (ImageNet / fine tuned image) | ✓ | ✓ | | ✓ COCO | concatenation | 80.17 ± 0.45 / 79.90 ± 0.49 |
| HFM, COCO attributes (reproduction of Cai et al.) | ✓ | ✓ | | ✓ COCO | hierarchical | 80.16 ± 0.78 |
| HFM, CLIP attributes (prior research variant) | ✓ | ✓ | | ✓ CLIP | hierarchical | 80.32 ± 0.38 |
| **HFM + OCR + attributes (practical contribution)** | ✓ | ✓ | ✓ | ✓ COCO | hierarchical with missing OCR masking | **80.76 ± 0.03** |

Means ± standard deviation over seeds 42, 43, and 44 on the test split (2,409
rows), fixed 0.5 probability threshold.

## Running the notebooks

Run the notebooks on Kaggle with a GPU (T4):

1. `fusion_ocr/save-image-ocr.ipynb` — installs PaddleOCR if needed and writes
   `image_ocr.csv` for all MMSD images.
2. `fusion_ocr/fusion-model.ipynb` — trains the four modality model for seeds
   42, 43, 44, selecting the checkpoint by validation F1.
3. `fusion_ocr/fusion-eval.ipynb` — loads the three checkpoints, evaluates
   `test2` with and without OCR, and writes `results.json` and
   `test_predictions.csv` per seed.

Saved outputs for the submitted model are already in
`fusion_ocr/result/`.


