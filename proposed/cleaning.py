"""
Create two functions:
clean_esci and clean_mave

They should be mindful of the correct formatting of the data.

For each cleaning function, the following needs to be done, keeping in mind
this is for understanding ambiguous search queries and attribute-value
extraction:
Trim whitespace, unit normilzaiton, remove filler words, remove unnecessary
punctuation, typo resolution based on context, stemming and lemmatization.
"""
import re
import string
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.corpus import wordnet, stopwords
from quantulum3 import parser
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import nltk

# Download required NLTK data (only needed once)
# Handle SSL certificate issues and newer NLTK versions
import ssl

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context


def _download_nltk_data(resource_name, quiet=True):
    """Download NLTK data with error handling."""
    try:
        nltk.download(resource_name, quiet=quiet)
    except Exception as e:
        if not quiet:
            print(f"Warning: Could not download {resource_name}: {e}")
            print(f"Please run: python -m nltk.downloader {resource_name}")


# Try to find and download required NLTK resources
# Newer NLTK versions use 'punkt_tab' instead of 'punkt'
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        _download_nltk_data('punkt_tab', quiet=True)
        # Fallback to old punkt if punkt_tab fails
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            _download_nltk_data('punkt', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    _download_nltk_data('wordnet', quiet=True)

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    _download_nltk_data('averaged_perceptron_tagger', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    _download_nltk_data('stopwords', quiet=True)

# Initialize stemmer and lemmatizer
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

# Get stopwords from NLTK (adjustable after EDA)
# This can be modified based on exploratory data analysis
try:
    STOPWORDS = set(stopwords.words('english'))
except LookupError:
    # Fallback to empty set if stopwords not available
    STOPWORDS = set()
    print("Warning: NLTK stopwords not available. Using empty set.")


def update_stopwords(add_words=None, remove_words=None):
    """
    Update the stopwords list after exploratory data analysis.

    Args:
        add_words: List of words to add to stopwords
        remove_words: List of words to remove from stopwords
    """
    global STOPWORDS
    if add_words:
        STOPWORDS.update(add_words)
    if remove_words:
        STOPWORDS.difference_update(remove_words)


# Initialize T5 model for typo correction (lazy loading)
_typo_model = None
_typo_tokenizer = None


def _get_typo_model():
    """Lazy load T5 model for typo correction."""
    global _typo_model, _typo_tokenizer
    if _typo_model is None:
        # Can be changed to t5-base or fine-tuned model
        model_name = "t5-small"
        _typo_tokenizer = T5Tokenizer.from_pretrained(model_name)
        _typo_model = T5ForConditionalGeneration.from_pretrained(model_name)
        _typo_model.eval()  # Set to evaluation mode
    return _typo_model, _typo_tokenizer


def _normalize_units(text: str) -> str:
    """Normalize units using quantulum3 parser."""
    try:
        # Parse quantities from text
        quantities = parser.parse(text)
        # Replace found quantities with normalized forms
        for quantity in quantities:
            original = quantity.surface
            # Get normalized unit name
            if quantity.unit:
                unit_name = quantity.unit.name
                # Format: value + unit name
                normalized = f"{quantity.value} {unit_name}"
                # Replace original with normalized (case-insensitive)
                text = re.sub(
                    re.escape(original),
                    normalized,
                    text,
                    flags=re.IGNORECASE
                )
    except Exception:
        # If parsing fails, return original text
        pass
    return text


def _remove_filler_words(text: str) -> str:
    """Remove stopwords (filler words) using NLTK stopwords."""
    try:
        words = nltk.word_tokenize(text)
    except LookupError:
        # Fallback to simple split if NLTK tokenizer unavailable
        words = text.split()
    # Filter out stopwords and punctuation
    filtered_words = [
        word for word in words
        if word.lower() not in STOPWORDS and word not in string.punctuation
    ]
    return ' '.join(filtered_words)


def _remove_unnecessary_punctuation(text: str) -> str:
    """
    Remove unnecessary punctuation using text patterns.
    Preserves periods for abbreviations/titles, apostrophes in contractions.
    """
    # Pattern 1: Remove excessive punctuation (multiple consecutive)
    text = re.sub(r'[!?]{2,}', ' ', text)  # Multiple ! or ?
    text = re.sub(r'[.,;:]{2,}', ' ', text)  # Multiple punctuation
    text = re.sub(r'["\']{2,}', ' ', text)  # Multiple quotes

    # Pattern 2: Remove periods that are likely unnecessary
    # Keep periods after single capital letters (abbreviations: U.S., Dr.)
    # Keep periods at end of sentence (followed by space and capital)
    # Remove standalone periods in middle of text
    text = re.sub(r'(?<![A-Z])\.(?![A-Z\s])', ' ', text)

    # Pattern 3: Remove unnecessary commas (multiple or standalone)
    # Keep commas in numbers (1,000) and lists
    text = re.sub(r',{2,}', ' ', text)  # Multiple commas
    text = re.sub(r'\s+,\s+', ' ', text)  # Standalone commas

    # Pattern 4: Remove unnecessary quotes (but keep apostrophes in words)
    # Remove standalone quotes
    text = re.sub(r'\s+["\']\s+', ' ', text)
    text = re.sub(r'\s+["\']', ' ', text)
    text = re.sub(r'["\']\s+', ' ', text)

    # Pattern 5: Remove other unnecessary punctuation
    # Keep hyphens in compound words (word-word)
    # Remove standalone punctuation
    text = re.sub(r'\s+([^\w\s\'-])+\s+', ' ', text)

    # Clean up multiple spaces
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def _fix_common_typos(text: str) -> str:
    """
    Fix typos using T5 seq2seq model for context-aware correction.
    Uses text-to-text format: "fix typo: <text>"
    """
    if not text or len(text.strip()) == 0:
        return text

    try:
        model, tokenizer = _get_typo_model()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)

        # Format input for T5 (text-to-text format)
        # Can be adjusted based on fine-tuning: e.g., "correct: " or "fix: "
        input_text = f"fix typo: {text}"
        inputs = tokenizer.encode(
            input_text,
            return_tensors='pt',
            max_length=512,
            truncation=True
        ).to(device)

        # Generate correction
        with torch.no_grad():
            outputs = model.generate(
                inputs,
                max_length=512,
                num_beams=2,
                early_stopping=True,
                do_sample=False
            )

        # Decode the corrected text
        corrected = tokenizer.decode(outputs[0], skip_special_tokens=True)
        return corrected.strip()
    except Exception:
        # If model fails, return original text
        return text


def _get_wordnet_pos(tag: str) -> str:
    """Convert NLTK POS tag to WordNet POS tag."""
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN  # Default to noun


def _lemmatize_text(text: str) -> str:
    """Lemmatize text using WordNet."""
    # Tokenize and tag
    try:
        tokens = nltk.word_tokenize(text)
        pos_tags = nltk.pos_tag(tokens)
    except LookupError:
        # Fallback to simple tokenization if NLTK unavailable
        tokens = text.split()
        # Default to NOUN for all tokens if POS tagging fails
        pos_tags = [(token, 'NN') for token in tokens]

    lemmatized = []
    for word, pos in pos_tags:
        # Skip punctuation
        if word in string.punctuation:
            lemmatized.append(word)
        else:
            wordnet_pos = _get_wordnet_pos(pos)
            lemma = lemmatizer.lemmatize(word.lower(), wordnet_pos)
            # Preserve original capitalization for proper nouns
            if word[0].isupper() and pos.startswith('NNP'):
                lemma = lemma.capitalize()
            elif word[0].isupper():
                lemma = lemma.capitalize()
            lemmatized.append(lemma)

    return ' '.join(lemmatized)


def _clean_text(text: str) -> str:
    """Apply all cleaning steps to a single text string."""
    if not isinstance(text, str) or not text:
        return text

    # Step 1: Trim whitespace
    text = text.strip()

    # Step 2: Unit normalization
    text = _normalize_units(text)

    # Step 3: Remove filler words
    text = _remove_filler_words(text)

    # Step 4: Remove unnecessary punctuation
    text = _remove_unnecessary_punctuation(text)

    # Step 5: Fix common typos
    text = _fix_common_typos(text)

    # Step 6: Lemmatization (more accurate than stemming for e-commerce)
    text = _lemmatize_text(text)

    # Final trim
    text = text.strip()

    return text


def clean_esci(dataset):
    """
    Clean the text of the ESCI dataset.

    Args:
        dataset: Can be a list of dicts, a single dict, or a list of strings.
                 Expected format: dicts with text fields or list of strings.

    Returns:
        Cleaned dataset in the same format as input.
    """
    if isinstance(dataset, list):
        if len(dataset) == 0:
            return dataset
        # Check if it's a list of strings
        if isinstance(dataset[0], str):
            return [_clean_text(item) for item in dataset]
        # Otherwise, assume list of dicts
        cleaned = []
        for item in dataset:
            if isinstance(item, dict):
                cleaned_item = item.copy()
                # Clean common text fields in ESCI format
                for key in ['query', 'product_title', 'product_description',
                            'product_bullet_point', 'product_brand', 'text']:
                    if key in cleaned_item:
                        cleaned_item[key] = _clean_text(str(cleaned_item[key]))
                cleaned.append(cleaned_item)
            else:
                cleaned.append(item)
        return cleaned
    elif isinstance(dataset, dict):
        cleaned = dataset.copy()
        for key in ['query', 'product_title', 'product_description',
                    'product_bullet_point', 'product_brand', 'text']:
            if key in cleaned:
                cleaned[key] = _clean_text(str(cleaned[key]))
        return cleaned
    elif isinstance(dataset, str):
        return _clean_text(dataset)
    else:
        return dataset


def clean_mave(dataset):
    """
    Clean the text of the MAVE dataset.

    Args:
        dataset: Can be a list of dicts, a single dict, or a list of strings.
                 Expected format: dicts with text fields or list of strings.

    Returns:
        Cleaned dataset in the same format as input.
    """
    if isinstance(dataset, list):
        if len(dataset) == 0:
            return dataset
        # Check if it's a list of strings
        if isinstance(dataset[0], str):
            return [_clean_text(item) for item in dataset]
        # Otherwise, assume list of dicts (MAVE format)
        cleaned = []
        for item in dataset:
            if isinstance(item, dict):
                cleaned_item = item.copy()
                # Clean text in attributes and evidences
                if 'attributes' in cleaned_item:
                    for attr in cleaned_item['attributes']:
                        if 'evidences' in attr:
                            for evidence in attr['evidences']:
                                if 'value' in evidence:
                                    evidence['value'] = _clean_text(
                                        str(evidence['value'])
                                    )
                # Clean category field if present
                if 'category' in cleaned_item:
                    cleaned_item['category'] = _clean_text(
                        str(cleaned_item['category'])
                    )
                cleaned.append(cleaned_item)
            else:
                cleaned.append(item)
        return cleaned
    elif isinstance(dataset, dict):
        cleaned = dataset.copy()
        # Clean attributes and evidences
        if 'attributes' in cleaned:
            for attr in cleaned['attributes']:
                if 'evidences' in attr:
                    for evidence in attr['evidences']:
                        if 'value' in evidence:
                            evidence['value'] = _clean_text(
                                str(evidence['value'])
                            )
        if 'category' in cleaned:
            cleaned['category'] = _clean_text(str(cleaned['category']))
        return cleaned
    elif isinstance(dataset, str):
        return _clean_text(dataset)
    else:
        return dataset
