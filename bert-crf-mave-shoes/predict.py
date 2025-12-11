"""
Inference script for BERT-CRF NER model.
"""
import argparse
import torch
from transformers import AutoTokenizer
from model import BertCRF


def predict(model, tokenizer, text, label2idx, idx2labels, device):
    """
    Predict NER labels for input text.

    Args:
        model: Trained BertCRF model
        tokenizer: BERT tokenizer
        text: Input text string
        label2idx: Label to index mapping
        idx2labels: Index to label list
        device: torch device

    Returns:
        tokens: List of words
        predicted_labels: List of predicted labels
    """
    # Simple whitespace tokenization
    tokens = text.split()

    # Tokenize with BERT
    encoding = tokenizer(
        tokens,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    # Build orig_to_tok_index
    word_ids = encoding.word_ids()
    orig_to_tok_index = []
    prev_word_idx = None

    for subword_idx, word_idx in enumerate(word_ids):
        if word_idx is None:
            continue
        if word_idx != prev_word_idx:
            orig_to_tok_index.append(subword_idx)
            prev_word_idx = word_idx

    # Prepare tensors
    subword_input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)
    orig_to_tok_index = torch.tensor([orig_to_tok_index], device=device)
    word_seq_lens = torch.tensor([len(tokens)], device=device)

    # Predict
    model.eval()
    with torch.no_grad():
        _, pred_label_ids = model(
            subword_input_ids=subword_input_ids,
            orig_to_tok_index=orig_to_tok_index,
            attention_mask=attention_mask,
            word_seq_lens=word_seq_lens,
            labels=None
        )

    # Convert to labels (reverse the path since CRF returns reversed)
    pred_label_ids = pred_label_ids[0, :len(tokens)].cpu().tolist()
    pred_label_ids = list(reversed(pred_label_ids))
    predicted_labels = [idx2labels[idx] for idx in pred_label_ids]

    return tokens, predicted_labels


def main():
    parser = argparse.ArgumentParser(description="Predict NER labels with BERT-CRF")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--text", required=True, help="Input text to predict")
    parser.add_argument("--device", default="auto", help="Device: cuda/mps/cpu/auto")

    args = parser.parse_args()

    # Device selection
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    label2idx = checkpoint["label2idx"]
    idx2labels = checkpoint["idx2labels"]
    model_name = checkpoint["model_name"]

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    # Create model
    model = BertCRF(
        bert_model_name=model_name,
        label2idx=label2idx,
        idx2labels=idx2labels,
        add_bio_constraint=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    # Predict
    tokens, predicted_labels = predict(model, tokenizer, args.text, label2idx, idx2labels, device)

    # Print results
    print("\nPrediction:")
    print(f"Tokens: {tokens}")
    print(f"Labels: {predicted_labels}")

    # Extract entities
    entities = {}
    current_entity_type = None
    current_entity_tokens = []

    for token, label in zip(tokens, predicted_labels):
        if label.startswith("B-"):
            # Save previous entity
            if current_entity_type and current_entity_tokens:
                if current_entity_type not in entities:
                    entities[current_entity_type] = []
                entities[current_entity_type].append(" ".join(current_entity_tokens))

            # Start new entity
            current_entity_type = label[2:]
            current_entity_tokens = [token]

        elif label.startswith("I-"):
            # Continue entity
            entity_type = label[2:]
            if current_entity_type == entity_type:
                current_entity_tokens.append(token)
            else:
                # Invalid continuation, start new
                if current_entity_type and current_entity_tokens:
                    if current_entity_type not in entities:
                        entities[current_entity_type] = []
                    entities[current_entity_type].append(" ".join(current_entity_tokens))
                current_entity_type = entity_type
                current_entity_tokens = [token]

        else:  # O
            # Save previous entity
            if current_entity_type and current_entity_tokens:
                if current_entity_type not in entities:
                    entities[current_entity_type] = []
                entities[current_entity_type].append(" ".join(current_entity_tokens))
                current_entity_type = None
                current_entity_tokens = []

    # Save last entity
    if current_entity_type and current_entity_tokens:
        if current_entity_type not in entities:
            entities[current_entity_type] = []
        entities[current_entity_type].append(" ".join(current_entity_tokens))

    print(f"\nEntities: {entities}")


if __name__ == "__main__":
    main()
