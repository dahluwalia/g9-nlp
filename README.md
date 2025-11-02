# 🛍️ Ecom NER (BERT-CRF)

Token-level **e-commerce attribute extraction** using a Transformer encoder (e.g., BERT/MiniLM) with a CRF decoder.

* **Input:** user query → e.g., `"blue cotton shirt for women"`
* **Output:** structured attributes → `{"Color":"blue","Material":"cotton","ProductType":"shirt","Gender":"women"}`

> ⚠️ **Note:** DRC (Decorative-Relation Correction) is included in the repo but **not integrated** into inference yet.

---

## 📁 Project Structure

```
ecom_ner/
├── requirements.txt        # Torch + Transformers + CRF
├── schema.json             # Attribute list + tagging scheme (BIO)
├── train.jsonl             # Training set (JSONL)
├── dev.jsonl               # Dev/validation set (JSONL)
├── data.py                 # Dataset + token/label alignment
├── models.py               # Encoder → Linear → CRF
├── train_ner.py            # Training loop & checkpointing
├── infer.py                # Inference (decode & span stitching)
├── drc.py                  # Optional: DRC plausibility scorer
└── train_drc.py            # DRC training (not used in infer.py)
```

---

## ⚙️ Installation (CPU-Friendly)

```bash
# CPU-only PyTorch (recommended)
pip install "torch>=2.2.0" --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**Tips**

* For faster inference on CPU:
  `--model_name microsoft/MiniLM-L6-H384-uncased`
* Works fully offline once models are cached.

---

## 🧾 Data Format

Each example in `train.jsonl` / `dev.jsonl`:

```json
{"tokens": ["blue","cotton","shirt","for","women"],
 "labels": ["B-Color","B-Material","B-ProductType","O","B-Gender"]}
```

**Rules**

* `len(tokens) == len(labels)`
* Multi-token attributes: `B-Attr` + `I-Attr`
* `O` = non-attribute tokens
* All attribute names must exist in `schema.json`

Example schema:

```json
{
  "attributes": ["ProductType","Color","Material","Gender"],
  "tagging": "BIO"
}
```

---

## 🧠 Training

```bash
python train_ner.py \
  --schema schema.json \
  --train train.jsonl \
  --dev dev.jsonl \
  --model_name distilbert-base-uncased \
  --epochs 5 --batch_size 8 --lr 2e-5 --max_len 64
```

* Best checkpoint saved at `ckpt/bert_crf.pt`
* Metadata includes `tags`, `attributes`, and `model_name`

### Example Dataset

The provided synthetic dataset contains:

* **2000** training examples
* **500** dev examples
* Attributes: `Color`, `Material`, `ProductType`, `Gender`

---

## 🔍 Inference (no DRC)

```bash
python infer.py --ckpt ckpt/bert_crf.pt --query "blue cotton shirt for women"
```

**Output**

```
TOKENS: ['blue','cotton','shirt','for','women']
TAGS:   ['B-Color','B-Material','B-ProductType','O','B-Gender']
ATTRS:  {"Color":"blue","Material":"cotton","ProductType":"shirt","Gender":"women"}
```

`infer.py`:

* Runs Viterbi decoding via CRF
* Converts subword outputs to token-level BIO tags
* Merges multi-token spans into clean JSON attribute output

---

## 🧩 Optional: DRC (Decorative-Relation Correction)

**Goal:** Re-rank or filter attributes by plausibility of `(attribute_value, ProductType)` pairs.

**Example DRC training data**

```json
{"attr_text":"red","product_text":"shirt","label":1}
{"attr_text":"leather","product_text":"wallet","label":1}
{"attr_text":"leather","product_text":"milk","label":0}
```

**Train DRC**

```bash
python train_drc.py --pairs drc_pairs.jsonl --model_name distilbert-base-uncased
```

Integration idea:

1. Decode spans from NER.
2. For each `(attr_text, product_text)` pair, get DRC score.
3. Keep only plausible pairs (`score ≥ threshold`).

---

## 🧩 Why CRF?

Without CRF:

```
B-ProductType, B-ProductType  →  “swimming suit”
```

CRF enforces valid transitions:

```
B-ProductType, I-ProductType  ✅
```

→ ensuring coherent multi-token attribute spans.

---

## 🧪 Example Test Queries

Try verifying with:

```
blue cotton shirt for women
red leather jacket for men
green wool sweater
nike running shoes for boys
purple dress
```

---

## 📜 License

Educational/research use only. Check dependent library licenses for commercial applications.

---

Would you like me to include **a “Quick Start” block** at the top (so it runs end-to-end from schema → train → infer)?
