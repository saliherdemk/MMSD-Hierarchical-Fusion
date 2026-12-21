import os
from pathlib import Path

# PaddleOCR 3 on CPU can crash in oneDNN; use the plain Paddle backend instead.
os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "False")

import gradio as gr
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torchvision import models, transforms

DEMO_DIR = Path(__file__).resolve().parent
ARTIFACTS = Path(os.environ.get("DEMO_ARTIFACTS", DEMO_DIR / "artifacts"))
SEED = int(os.environ.get("DEMO_SEED", "42"))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BLOCKED = {"sarcasm", "sarcastic", "reposting", "<url>", "joke", "humour",
           "humor", "jokes", "irony", "ironic", "exgag"}
SEQ_LEN = 75
MODEL_NAME = "resnetv2_50.a1h_in1k"


class Attention(nn.Module):
    def __init__(self, raw_size, guide_size):
        super().__init__()
        hidden = (raw_size + guide_size) // 2
        self.raw = nn.Linear(raw_size, hidden)
        self.guide = nn.Linear(guide_size, hidden, bias=False)
        self.score = nn.Linear(hidden, 1)

    def forward(self, sequence, guide, mask=None):
        scores = self.score(torch.tanh(self.raw(sequence) + self.guide(guide).unsqueeze(1)))
        if mask is not None:
            scores = scores.masked_fill(~mask.unsqueeze(-1), -torch.inf)
        return scores.softmax(dim=1)


class TextImageHFM(nn.Module):
    def __init__(self, word_weights, attribute_weights):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(word_weights, freeze=False, padding_idx=0)
        self.attribute_embedding = nn.Embedding.from_pretrained(attribute_weights, freeze=False)
        self.dropout = nn.Dropout(0.2)
        self.lstm = nn.LSTM(200, 256, batch_first=True, bidirectional=True)
        self.initial_state = nn.Linear(1024, 4 * 256)
        self.image = nn.Linear(2048, 1024)
        sizes = [1024, 512, 200, 200]
        self.attention = nn.ModuleList([
            nn.ModuleList([Attention(raw, guide) for guide in sizes]) for raw in sizes])
        self.scores = nn.ModuleList([nn.Linear(size, 1) for size in sizes])
        self.projections = nn.ModuleList([nn.Linear(size, 512) for size in sizes])
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def forward(self, tokens, images, ocr, attributes):
        lengths = tokens.ne(0).sum(1)
        mask = torch.arange(tokens.size(1), device=tokens.device)[None] < lengths[:, None]

        ocr_lengths = ocr.ne(0).sum(1)
        has_ocr = ocr_lengths > 0
        ocr_valid = torch.arange(ocr.size(1), device=ocr.device)[None] < ocr_lengths[:, None]
        ocr_mask = ocr_valid.clone()
        ocr_mask[:, 0] |= ~has_ocr

        image = self.image(images).relu()
        image_guide = image.mean(1)
        h_forward, h_backward, c_forward, c_backward = self.initial_state(image_guide).relu().chunk(4, dim=1)

        embedded = self.dropout(self.embedding(tokens))
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        text, _ = self.lstm(
            packed,
            (torch.stack([h_forward, h_backward]),
             torch.stack([c_forward, c_backward]))
        )
        text, _ = pad_packed_sequence(text, batch_first=True, total_length=tokens.size(1))
        text_guide = (text * mask.unsqueeze(-1)).sum(1) / lengths.unsqueeze(1)

        ocr_raw = self.dropout(self.embedding(ocr))
        ocr_guide = (ocr_raw * ocr_valid.unsqueeze(-1)).sum(1) / ocr_lengths.clamp(min=1).unsqueeze(1)

        attribute_raw = self.attribute_embedding(attributes)
        attribute_guide = attribute_raw.mean(1)

        raw = [image, text, ocr_raw, attribute_raw]
        guides = [image_guide, text_guide, ocr_guide, attribute_guide]
        masks = [None, mask, ocr_mask, None]
        vectors = []
        for sequence, attentions, seq_mask in zip(raw, self.attention, masks):
            weights = torch.stack([
                attention(sequence, guide, seq_mask)
                for attention, guide in zip(attentions, guides)
            ]).mean(0)
            vectors.append((weights * sequence).sum(1))

        scores = [score(vector) for score, vector in zip(self.scores, vectors)]
        scores[2] = scores[2].masked_fill(~has_ocr.unsqueeze(1), -torch.inf)
        weights = torch.cat(scores, dim=1).softmax(1)

        projected = torch.stack([projection(vector) for projection, vector in
                                 zip(self.projections, vectors)], dim=1)
        fused = (weights.unsqueeze(-1) * projected).sum(1)

        return self.classifier(fused).squeeze(1)


class SpatialEncoder(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, inputs):
        return self.backbone.forward_features(inputs)


class DemoPipeline:
    def __init__(self):
        import pickle

        model_path = ARTIFACTS / f"best_model_seed_{SEED}.pth"
        assets = {
            "final model": model_path,
            "word vocab": ARTIFACTS / "words" / "vocab",
            "word vectors": ARTIFACTS / "words" / "vector",
            "attribute vocab": ARTIFACTS / "ExtractWords" / "vocab",
            "attribute vectors": ARTIFACTS / "ExtractWords" / "vector",
            "image encoder": ARTIFACTS / "finetuned_resnet50v2.pt",
            "attribute predictor": ARTIFACTS / "resnet101_coco.pt",
        }
        missing = [name for name, path in assets.items() if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Missing demo artifacts in " + str(ARTIFACTS) + ": " + ", ".join(missing)
            )

        with assets["word vocab"].open("rb") as stream:
            self.vocab = pickle.load(stream, encoding="latin1")
        word_weights = torch.tensor(
            np.loadtxt(assets["word vectors"], dtype=np.float32))
        with assets["attribute vocab"].open("rb") as stream:
            self.attribute_vocab = pickle.load(stream, encoding="latin1")
        attribute_weights = torch.tensor(
            np.loadtxt(assets["attribute vectors"], dtype=np.float32))

        self.model = TextImageHFM(word_weights, attribute_weights).to(DEVICE)
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=True)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        import timm

        image_backbone = timm.create_model(MODEL_NAME, pretrained=False, num_classes=1)
        image_checkpoint = torch.load(assets["image encoder"], map_location="cpu", weights_only=True)
        image_backbone.load_state_dict(image_checkpoint["model"])
        image_backbone.requires_grad_(False).eval().to(DEVICE)
        self.image_encoder = SpatialEncoder(image_backbone).eval()
        self.image_mean = torch.tensor(
            image_backbone.pretrained_cfg["mean"], dtype=torch.float32).view(1, 3, 1, 1)
        self.image_std = torch.tensor(
            image_backbone.pretrained_cfg["std"], dtype=torch.float32).view(1, 3, 1, 1)

        attribute_checkpoint = torch.load(
            assets["attribute predictor"], map_location="cpu", weights_only=True)
        self.attribute_names = attribute_checkpoint["attributes"]
        attribute_model = models.resnet101(weights=None)
        attribute_model.fc = nn.Linear(
            attribute_model.fc.in_features, len(self.attribute_names))
        state = attribute_checkpoint["model"]
        if next(iter(state)).startswith("module."):
            state = {key.removeprefix("module."): value for key, value in state.items()}
        attribute_model.load_state_dict(state)
        self.attribute_model = attribute_model.eval().to(DEVICE)
        self.attribute_transform = transforms.Compose([
            transforms.Resize((448, 448)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        import paddle
        from paddleocr import PaddleOCR

        ocr_device = (
            "gpu:0"
            if paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
            else "cpu"
        )
        self.ocr = PaddleOCR(
            lang="en",
            device=ocr_device,
            text_recognition_batch_size=32,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

    def extract_ocr(self, image):
        path = None
        try:
            import tempfile

            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
                path = handle.name
            image.convert("RGB").save(path)
            result = next(iter(self.ocr.predict(path)), None)
            if result is None:
                return ""
            raw = result.json
            data = raw.get("res", raw) if isinstance(raw, dict) else raw
            return " ".join(
                text for text, score in zip(
                    data.get("rec_texts", []), data.get("rec_scores", []))
                if text.strip() and float(score) >= 0.5
            )
        finally:
            if path and os.path.exists(path):
                os.remove(path)

    def token_ids(self, text):
        words = text.split()[:SEQ_LEN]
        return [self.vocab.get(word, self.vocab["<unk>"]) for word in words]

    @torch.inference_mode()
    def predict(self, text, image):
        tokens = torch.zeros(1, SEQ_LEN, dtype=torch.long)
        ids = self.token_ids(text or "")
        tokens[0, :len(ids)] = torch.tensor(ids, dtype=torch.long)

        ocr_text = self.extract_ocr(image)
        ocr_words = [
            word for word in ocr_text.lower().split() if word not in BLOCKED
        ][:SEQ_LEN]
        ocr = torch.zeros(1, SEQ_LEN, dtype=torch.long)
        ocr_ids = [self.vocab.get(word, self.vocab["<unk>"]) for word in ocr_words]
        ocr[0, :len(ocr_ids)] = torch.tensor(ocr_ids, dtype=torch.long)

        resized = image.convert("RGB").resize((448, 448), Image.Resampling.BICUBIC)
        pixels = np.asarray(resized, dtype=np.float32).copy()
        batch = torch.from_numpy(pixels).permute(2, 0, 1) / 255.0
        batch = ((batch.unsqueeze(0) - self.image_mean) / self.image_std).to(DEVICE)
        spatial = self.image_encoder(batch)
        regions = spatial.flatten(2).transpose(1, 2).contiguous()

        attribute_input = self.attribute_transform(image.convert("RGB")).unsqueeze(0).to(DEVICE)
        scores = self.attribute_model(attribute_input).sigmoid().cpu()[0]
        top = scores.topk(5).indices.tolist()
        attribute_words = [self.attribute_names[index] for index in top]
        attribute_ids = [
            self.attribute_vocab.get(word, self.attribute_vocab["<unk>"])
            for word in attribute_words
        ]
        attributes = torch.tensor([attribute_ids], dtype=torch.long)

        logit = self.model(
            tokens.to(DEVICE), regions, ocr.to(DEVICE), attributes.to(DEVICE))
        probability = float(logit.sigmoid().cpu())
        return probability, ocr_text, " ".join(attribute_words)


def predict(text, image):
    if not (text or "").strip():
        return None, "", "", "Please enter the tweet text."
    if image is None:
        return None, "", "", "Please upload an image."
    try:
        probability, ocr_text, attribute_text = get_pipeline().predict(text, image)
    except Exception as error:
        return None, "", "", str(error)
    return (
        {"Sarcastic": probability, "Not sarcastic": 1.0 - probability},
        ocr_text or "[no text detected]",
        attribute_text,
        f"P(sarcastic) = {probability:.4f} (threshold 0.5)",
    )


_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = DemoPipeline()
    return _pipeline


if __name__ == "__main__":
    iface = gr.Interface(
        fn=predict,
        inputs=[
            gr.Textbox(label="Tweet text", placeholder="Type the tweet..."),
            gr.Image(type="pil", label="Tweet image"),
        ],
        outputs=[
            gr.Label(label="Prediction", num_top_classes=2),
            gr.Textbox(label="OCR text read from image", lines=6, max_lines=12),
            gr.Textbox(label="Predicted image attributes"),
            gr.Textbox(label="Status"),
        ],
        title="MMSD Sarcasm Detection",
        description=(
            "Multimodal sarcasm classifier using tweet text, image regions, "
            "OCR text, and predicted image attributes. Place the model files "
            "in demo/artifacts/ before running."
        ),
    )
    iface.launch()
