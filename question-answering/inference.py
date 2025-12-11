import argparse
import json
import torch
from pathlib import Path
from typing import List, Dict, Union
from transformers import AutoTokenizer, AutoModelForTokenClassification
from tqdm import tqdm


class MAVEInference:
    """
    Inference class for MAVE attribute value extraction.

    Loads a trained model and extracts attribute values from product text.
    """

    def __init__(self, model_path: str, device: str = None):
        """
        Initialize the inference model.

        Args:
            model_path: Path to trained model directory
            device: Device to run on ('cuda', 'cpu', or None for auto)
        """
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Loading model from: {model_path}")
        print(f"Using device: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForTokenClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

        # Check if model uses token_type_ids
        self.use_token_type_ids = 'roberta' not in self.tokenizer.name_or_path.lower()

        print("Model loaded successfully")

    def extract_attribute(
        self,
        category: str,
        attribute_key: str,
        paragraphs: Union[str, List[str]],
        confidence_threshold: float = 0.5
    ) -> Dict:
        """
        Extract attribute value from product text.

        Args:
            category: Product category (e.g., "Shorts")
            attribute_key: Attribute to extract (e.g., "Pattern")
            paragraphs: Product text (string or list of strings)
            confidence_threshold: Minimum confidence to consider a token as evidence

        Returns:
            Dictionary with extracted values and metadata
        """
        # Normalize paragraphs to list
        if isinstance(paragraphs, str):
            paragraphs = [paragraphs]

        # Build query and context
        query_text = f"{category} {self.tokenizer.sep_token} {attribute_key}"
        context_text = ' '.join(paragraphs)

        # Tokenize
        query_encoding = self.tokenizer(
            query_text,
            add_special_tokens=False,
            return_offsets_mapping=False,
            truncation=True,
            max_length=512
        )

        context_encoding = self.tokenizer(
            context_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=True,
            max_length=512
        )

        # Build input sequence
        input_ids = (
            [self.tokenizer.cls_token_id] +
            query_encoding['input_ids'] +
            [self.tokenizer.sep_token_id] +
            context_encoding['input_ids'] +
            [self.tokenizer.sep_token_id]
        )

        # Build token_type_ids
        query_length = 1 + len(query_encoding['input_ids']) + 1
        context_length = len(context_encoding['input_ids']) + 1
        token_type_ids = [0] * query_length + [1] * context_length

        # Truncate if needed
        max_length = self.tokenizer.model_max_length
        if len(input_ids) > max_length:
            keep_query = input_ids[:query_length]
            keep_query_token_types = token_type_ids[:query_length]

            remaining_space = max_length - query_length
            truncated_context = input_ids[query_length:query_length + remaining_space - 1]
            truncated_context_token_types = token_type_ids[query_length:query_length + remaining_space - 1]

            input_ids = keep_query + truncated_context + [self.tokenizer.sep_token_id]
            token_type_ids = keep_query_token_types + truncated_context_token_types + [1]
            context_encoding['offset_mapping'] = context_encoding['offset_mapping'][:remaining_space - 1]

        # Create attention mask
        attention_mask = [1] * len(input_ids)

        # Convert to tensors
        inputs = {
            'input_ids': torch.tensor([input_ids], dtype=torch.long).to(self.device),
            'attention_mask': torch.tensor([attention_mask], dtype=torch.long).to(self.device)
        }

        if self.use_token_type_ids:
            inputs['token_type_ids'] = torch.tensor([token_type_ids], dtype=torch.long).to(self.device)

        # Run inference
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits[0]  # Shape: [seq_len, 2]
            probabilities = torch.softmax(logits, dim=-1)
            predictions = probabilities[:, 1]  # Probability of class 1 (evidence)

        # Extract evidence spans
        context_start_idx = query_length
        evidence_tokens = []

        for i, (token_id, prob) in enumerate(zip(input_ids[context_start_idx:], predictions[context_start_idx:])):
            if prob >= confidence_threshold:
                token = self.tokenizer.decode([token_id])
                confidence = prob.item()
                evidence_tokens.append({
                    'token': token,
                    'position': i,
                    'confidence': confidence
                })

        # Merge consecutive tokens into spans
        spans = self._merge_token_spans(
            evidence_tokens,
            context_encoding['offset_mapping'],
            context_text
        )

        return {
            'category': category,
            'attribute_key': attribute_key,
            'extracted_values': spans,
            'num_evidence_tokens': len(evidence_tokens),
            'context_length': len(context_encoding['input_ids'])
        }

    def _merge_token_spans(
        self,
        evidence_tokens: List[Dict],
        offset_mapping: List[tuple],
        context_text: str
    ) -> List[Dict]:
        """
        Merge consecutive evidence tokens into text spans.

        Args:
            evidence_tokens: List of evidence token dicts
            offset_mapping: Character offsets for each token
            context_text: Original context text

        Returns:
            List of extracted value spans with text and confidence
        """
        if not evidence_tokens:
            return []

        spans = []
        current_span = {
            'tokens': [evidence_tokens[0]['token']],
            'start_pos': evidence_tokens[0]['position'],
            'end_pos': evidence_tokens[0]['position'],
            'confidences': [evidence_tokens[0]['confidence']]
        }

        for token_info in evidence_tokens[1:]:
            pos = token_info['position']

            # Check if consecutive
            if pos == current_span['end_pos'] + 1:
                current_span['tokens'].append(token_info['token'])
                current_span['end_pos'] = pos
                current_span['confidences'].append(token_info['confidence'])
            else:
                # Save current span and start new one
                spans.append(self._finalize_span(current_span, offset_mapping, context_text))
                current_span = {
                    'tokens': [token_info['token']],
                    'start_pos': pos,
                    'end_pos': pos,
                    'confidences': [token_info['confidence']]
                }

        # Add final span
        spans.append(self._finalize_span(current_span, offset_mapping, context_text))

        return spans

    def _finalize_span(
        self,
        span: Dict,
        offset_mapping: List[tuple],
        context_text: str
    ) -> Dict:
        """
        Convert token span to text span with character positions.

        Args:
            span: Token span dict
            offset_mapping: Character offsets
            context_text: Original text

        Returns:
            Finalized span dict with text and positions
        """
        start_pos = span['start_pos']
        end_pos = span['end_pos']

        # Get character positions from offset mapping
        char_start = offset_mapping[start_pos][0]
        char_end = offset_mapping[end_pos][1]

        # Extract actual text
        text = context_text[char_start:char_end]

        # Calculate average confidence
        avg_confidence = sum(span['confidences']) / len(span['confidences'])

        return {
            'text': text,
            'char_start': char_start,
            'char_end': char_end,
            'confidence': avg_confidence
        }

    def process_file_streaming(
        self,
        input_file: str,
        output_file: str,
        confidence_threshold: float = 0.5
    ):
        """
        Process JSONL file line-by-line without loading all into memory.

        Args:
            input_file: Path to input JSONL file
            output_file: Path to output JSONL file
            confidence_threshold: Minimum confidence threshold
        """
        # Create output directory if it doesn't exist
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Count lines for progress bar
        with open(input_file, 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)

        # Process line by line
        with open(input_file, 'r', encoding='utf-8') as f_in, \
             open(output_file, 'w', encoding='utf-8') as f_out:

            for line in tqdm(f_in, total=total_lines, desc="Processing"):
                example = json.loads(line)

                # Extract attribute
                result = self.extract_attribute(
                    category=example['category'],
                    attribute_key=example['attributes'][0]['key'],  # Flattened format
                    paragraphs=[p['text'] for p in example['paragraphs']],
                    confidence_threshold=confidence_threshold
                )

                # Add original ID for tracking
                result['id'] = example.get('id', None)

                # Write immediately
                f_out.write(json.dumps(result) + '\n')


def main():
    parser = argparse.ArgumentParser(description='Run inference on MAVE attribute extraction')

    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model directory')
    parser.add_argument('--input_file', type=str, default=None,
                        help='Input JSONL file with examples to process')
    parser.add_argument('--output_file', type=str, default=None,
                        help='Output file for predictions (JSONL format)')
    parser.add_argument('--confidence_threshold', type=float, default=0.5,
                        help='Minimum confidence threshold for evidence tokens')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda/cpu, default: auto)')

    # Single example mode
    parser.add_argument('--category', type=str, default=None,
                        help='Product category (for single example mode)')
    parser.add_argument('--attribute_key', type=str, default=None,
                        help='Attribute key to extract (for single example mode)')
    parser.add_argument('--text', type=str, default=None,
                        help='Product text (for single example mode)')

    args = parser.parse_args()

    # Load model
    inferencer = MAVEInference(args.model_path, device=args.device)

    # Single example mode
    if args.category and args.attribute_key and args.text:
        print("\n" + "="*50)
        print("Running single example inference")
        print("="*50)

        result = inferencer.extract_attribute(
            category=args.category,
            attribute_key=args.attribute_key,
            paragraphs=args.text,
            confidence_threshold=args.confidence_threshold
        )

        print(f"\nCategory: {result['category']}")
        print(f"Attribute: {result['attribute_key']}")
        print(f"\nExtracted Values ({len(result['extracted_values'])} spans):")

        if result['extracted_values']:
            for i, span in enumerate(result['extracted_values'], 1):
                print(f"\n  {i}. \"{span['text']}\"")
                print(f"     Position: {span['char_start']}-{span['char_end']}")
                print(f"     Confidence: {span['confidence']:.3f}")
        else:
            print("  (No values extracted)")

        print(f"\nMetadata:")
        print(f"  Evidence tokens: {result['num_evidence_tokens']}")
        print(f"  Context length: {result['context_length']} tokens")

    # Batch file mode (streaming)
    elif args.input_file:
        if not args.output_file:
            print("Error: --output_file is required for batch processing")
            return

        print("\n" + "="*50)
        print("Running batch inference")
        print("="*50)
        print(f"Input: {args.input_file}")
        print(f"Output: {args.output_file}")

        inferencer.process_file_streaming(
            input_file=args.input_file,
            output_file=args.output_file,
            confidence_threshold=args.confidence_threshold
        )

        print(f"\nProcessing complete! Results saved to {args.output_file}")

    else:
        parser.print_help()
        print("\nError: Must provide either:")
        print("  1. --input_file (and --output_file) for batch processing, OR")
        print("  2. --category, --attribute_key, and --text for single example")


if __name__ == '__main__':
    main()
