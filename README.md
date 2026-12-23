# MMSD Hierarchical Fusion

Multimodal sarcasm detection for tweets and images on the MMSD benchmark. The
repository reproduces the hierarchical fusion model (HFM) of Cai et al. (ACL
2019) and studies two extensions: replacing its COCO predicted image attributes
with frozen CLIP selected attributes, and adding text extracted from the image
by OCR as a fourth modality.

Two companion documents cover the project in detail:

- [PRACTICAL_README.md](PRACTICAL_README.md) — the practical project: problem,
  users, contribution, results, and how to run the final OCR model.
- [RESEARCH_README.md](RESEARCH_README.md) — the research record: all
  experiments, the CLIP attribute study, controls, and follow up ablations.

## Contributions

- **Final system:** extends HFM with image OCR text as an explicit fourth
  modality alongside tweet text, regional image features, and COCO attributes.
  OCR shares the tweet word vocabulary, and missing OCR is masked out of attention and the modality softmax.
- **Research study:** replaces COCO attributes with frozen CLIP rankings of
  descriptive and affective words, with matched attribute selection controls and
  seed level evaluation.

## Results

Test F1 (%) on MMSD `test2` (2,409 rows), mean ± standard deviation over seeds
42, 43, and 44:

| Model | Test F1 |
| --- | --- |
| Text only BiLSTM | 78.38 ± 0.36 |
| Concat2 (fine tuned image) | 79.72 ± 0.90 |
| Concat3 with COCO attributes (ImageNet / fine tuned) | 80.17 ± 0.45 / 79.90 ± 0.49 |
| HFM, COCO attributes (reproduction of Cai et al.) | 80.16 ± 0.78 |
| HFM, CLIP attributes | 80.32 ± 0.38 |
| **HFM + OCR + attributes (final model)** | **80.76 ± 0.03** |

The final model's checkpoints, notebooks, and saved per seed results are in
`fusion_ocr/`. The written reports are
[Kaymak_YZM5110_Practical.pdf](Kaymak_YZM5110_Practical.pdf) and
[Kaymak_YZM5110_Research.pdf](Kaymak_YZM5110_Research.pdf).

## Demo

[`demo/`](demo/) contains a local Gradio interface for the final OCR model.
Enter a tweet and its image to get the sarcasm probability, the OCR text read
from the image, and the five predicted image attributes. See
[demo/README.md](demo/README.md) for the model file layout and run steps, and
[demo/examples/](demo/examples/) for sample tweets and images with expected
outputs.
