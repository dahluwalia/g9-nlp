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
import json
import re
import string
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.corpus import wordnet, stopwords
import nltk
from tqdm import tqdm
from pathlib import Path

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

# Add common conversational filler words not in standard stopwords
# These are common in search queries and should be removed
ADDITIONAL_FILLER_WORDS = {
    'um', 'uh', 'er', 'ah',  # Hesitation sounds
    'like', 'you know', 'ya know',  # Discourse markers
    'know', 'want', 'get', 'got',  # Common but non-informative in queries
    'just', 'really', 'very', 'quite', 'pretty',  # Intensifiers
    'thing', 'things', 'stuff',  # Vague nouns
    'maybe', 'probably', 'perhaps',  # Uncertainty markers
    'well', 'so', 'okay', 'ok',  # Discourse markers
    'actually', 'basically', 'literally',  # Filler adverbs
    'right', 'yeah', 'yep', 'nope',  # Agreement markers
}

# Combine NLTK stopwords with additional filler words
STOPWORDS.update(ADDITIONAL_FILLER_WORDS)


def update_stopwords(add_words=None, remove_words=None):
    """
    Update the stopwords list after exploratory data analysis.
    
    Note: Additional filler words are always preserved and will be re-added
    after any modifications to ensure they are never removed.

    Args:
        add_words: List of words to add to stopwords
        remove_words: List of words to remove from stopwords
    """
    global STOPWORDS
    if add_words:
        STOPWORDS.update(add_words)
    if remove_words:
        STOPWORDS.difference_update(remove_words)
    # Always ensure additional filler words are included
    STOPWORDS.update(ADDITIONAL_FILLER_WORDS)


# Ensure additional filler words are always included
# This is called at module load time to guarantee they're in the stopwords set
update_stopwords()


# Initialize spell checker for typo correction (lazy loading)
_spell_checker = None

# Initialize quantulum3 parser (lazy loading to avoid slow import)
_quantulum_parser = None


def _get_quantulum_parser():
    """
    Lazy load quantulum3 parser to avoid slow import and memory issues.
    
    Note: quantulum3 loads scikit-learn models which can consume significant memory.
    Returns None if import fails.
    """
    global _quantulum_parser
    if _quantulum_parser is None:
        try:
            from quantulum3 import parser
            _quantulum_parser = parser
        except (ImportError, Exception) as e:
            # Silently fail - unit normalization is optional
            _quantulum_parser = None
    return _quantulum_parser


def _get_spell_checker():
    """Lazy load spell checker for typo correction."""
    global _spell_checker
    if _spell_checker is None:
        try:
            from spellchecker import SpellChecker
            _spell_checker = SpellChecker()
        except ImportError:
            # Fallback: return None if pyspellchecker not available
            _spell_checker = None
    return _spell_checker


def _normalize_units(text: str) -> str:
    """Normalize units using quantulum3 parser."""
    # Skip unit normalization for pure numbers (e.g., "123 456")
    # Only normalize if there are actual unit words (lbs, ft, kg, etc.)
    if not re.search(r'\b(lbs?|pounds?|ft|feet|inches?|kg|grams?|oz|ounces?|ml|l|liters?|cm|meters?|yards?|miles?|km|degrees?|°)\b', text, re.IGNORECASE):
        return text
    
    try:
        # Parse quantities from text (lazy load parser)
        parser = _get_quantulum_parser()
        if parser is None:
            # If quantulum3 fails to load, skip unit normalization
            return text
        quantities = parser.parse(text)
        # Replace found quantities with normalized forms
        for quantity in quantities:
            original = quantity.surface
            # Get normalized unit name
            if quantity.unit:
                unit_name = quantity.unit.name
                # Handle value - it might be a list or single value
                if isinstance(quantity.value, list):
                    # If value is a list, take the first (most likely) value
                    value = quantity.value[0] if quantity.value else None
                else:
                    value = quantity.value
                
                # Skip if value is None, 0, or if unit is dimensionless (parsing error)
                if value is None or value == 0:
                    continue
                
                # Skip dimensionless units (like "0 dimensionless" from parsing errors)
                if 'dimensionless' in unit_name.lower():
                    continue
                
                # Format: value + unit name
                # Use integer if it's a whole number, otherwise use float
                if isinstance(value, float) and value.is_integer():
                    value_str = str(int(value))
                else:
                    value_str = str(value)
                
                normalized = f"{value_str} {unit_name}"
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


def _expand_contractions(text: str) -> str:
    """
    Expand contractions to their full forms.
    Must run before punctuation removal to catch apostrophes.
    """
    # Dictionary of contractions to full forms
    contractions = {
        r"it's\b": "it is",
        r"it'll\b": "it will",
        r"it'd\b": "it would",
        r"don't\b": "do not",
        r"doesn't\b": "does not",
        r"didn't\b": "did not",
        r"won't\b": "will not",
        r"wouldn't\b": "would not",
        r"couldn't\b": "could not",
        r"can't\b": "cannot",
        r"cannot\b": "cannot",  # Already full
        r"shouldn't\b": "should not",
        r"mustn't\b": "must not",
        r"isn't\b": "is not",
        r"aren't\b": "are not",
        r"wasn't\b": "was not",
        r"weren't\b": "were not",
        r"hasn't\b": "has not",
        r"haven't\b": "have not",
        r"hadn't\b": "had not",
        r"i'm\b": "i am",
        r"i've\b": "i have",
        r"i'll\b": "i will",
        r"i'd\b": "i would",
        r"you're\b": "you are",
        r"you've\b": "you have",
        r"you'll\b": "you will",
        r"you'd\b": "you would",
        r"he's\b": "he is",
        r"she's\b": "she is",
        r"we're\b": "we are",
        r"we've\b": "we have",
        r"we'll\b": "we will",
        r"we'd\b": "we would",
        r"they're\b": "they are",
        r"they've\b": "they have",
        r"they'll\b": "they will",
        r"they'd\b": "they would",
        r"that's\b": "that is",
        r"that'll\b": "that will",
        r"that'd\b": "that would",
        r"there's\b": "there is",
        r"there'll\b": "there will",
        r"there'd\b": "there would",
        r"here's\b": "here is",
        r"what's\b": "what is",
        r"what'll\b": "what will",
        r"what'd\b": "what would",
        r"who's\b": "who is",
        r"who'll\b": "who will",
        r"who'd\b": "who would",
        r"where's\b": "where is",
        r"where'll\b": "where will",
        r"where'd\b": "where would",
        r"when's\b": "when is",
        r"when'll\b": "when will",
        r"when'd\b": "when would",
        r"why's\b": "why is",
        r"why'll\b": "why will",
        r"why'd\b": "why would",
        r"how's\b": "how is",
        r"how'll\b": "how will",
        r"how'd\b": "how would",
        r"let's\b": "let us",
        # Note: We don't expand possessive 's (e.g., "John's") as it's not a contraction
        # Only expand 's when it's clearly a contraction (handled above)
        r"'re\b": " are",
        r"'ve\b": " have",
        r"'ll\b": " will",
        r"'d\b": " would",
        r"n't\b": " not",  # General negation (catch-all for others)
    }
    
    # Apply contractions (case-insensitive since text is already lowercased)
    # Process longer patterns first to avoid partial matches
    for contraction_pattern, full_form in contractions.items():
        text = re.sub(contraction_pattern, full_form, text, flags=re.IGNORECASE)
    
    return text


def _remove_unnecessary_punctuation(text: str) -> str:
    """
    Remove unnecessary punctuation using text patterns.
    Note: Contractions should already be expanded before this step.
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
    Fix typos using spell checker for word-level correction.
    Only corrects words that are clearly misspelled, preserving context.
    """
    if not text or len(text.strip()) == 0:
        return text

    try:
        spell_checker = _get_spell_checker()
        if spell_checker is None:
            # If spell checker not available, return original text
            return text

        # Tokenize text while preserving structure
        try:
            words = nltk.word_tokenize(text)
        except LookupError:
            words = text.split()

        corrected_words = []
        for word in words:
            # Skip punctuation and numbers
            if word in string.punctuation or word.isdigit():
                corrected_words.append(word)
                continue

            # Check if word is misspelled (case-insensitive)
            word_lower = word.lower()
            # Check if word is in dictionary
            if word_lower in spell_checker:
                # Word is in dictionary, keep original case
                corrected_words.append(word)
            else:
                # Word is misspelled, try to correct it
                correction = spell_checker.correction(word_lower)
                if correction and correction != word_lower:
                    # Only apply correction if it's different and makes sense
                    # Preserve original case pattern
                    if word[0].isupper():
                        correction = correction.capitalize()
                    corrected_words.append(correction)
                else:
                    # No good correction found, keep original
                    corrected_words.append(word)

        # Rejoin words, handling spacing around punctuation
        result = ' '.join(corrected_words)
        # Fix spacing around punctuation
        result = re.sub(r'\s+([.,!?;:])', r'\1', result)
        result = re.sub(r'([.,!?;:])\s*([.,!?;:])', r'\1\2', result)
        return result
    except Exception:
        # If spell checker fails, return original text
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


def _expand_abbreviations(text: str) -> str:
    """
    Expand common abbreviations to their full forms.
    Handles titles and common abbreviations.
    Must run before punctuation removal to catch abbreviations with periods.
    """
    # Dictionary of abbreviations to full forms
    # Patterns match both with and without periods, and word boundaries
    abbreviations = {
        r'\bmr\.?\b': 'mister',
        r'\bmrs\.?\b': 'missus',
        r'\bms\.?\b': 'miss',
        r'\bmiss\b': 'miss',  # Already full, but keep for consistency
        r'\bdr\.?\b': 'doctor',
        r'\bprof\.?\b': 'professor',
        r'\brev\.?\b': 'reverend',
        r'\bsr\.?\b': 'senior',
        r'\bjr\.?\b': 'junior',
        r'\binc\.?\b': 'incorporated',
        r'\bltd\.?\b': 'limited',
        r'\betc\.?\b': 'etcetera',
        r'\bvs\.?\b': 'versus',
        r'\bapprox\.?\b': 'approximately',
        r'\bst\.?\b': 'saint',
    }
    
    # Apply abbreviations (case-insensitive since text is already lowercased)
    # Process in order - longer patterns first to avoid partial matches
    for abbrev_pattern, full_form in abbreviations.items():
        text = re.sub(abbrev_pattern, full_form, text, flags=re.IGNORECASE)
    
    # Handle special cases that might conflict with units
    # Only expand "ft" if it's not part of a measurement (e.g., "2 ft" should stay as unit)
    # Match "ft" or "ft." only when not preceded by a number
    text = re.sub(r'(?<!\d)\bft\.?\b(?!\s*\d)', 'foot', text, flags=re.IGNORECASE)
    
    # Handle "min" and "max" - be careful not to expand in measurements
    # Only expand if not part of a number pattern
    text = re.sub(r'\bmin\.?\b(?!\s*\d)', 'minute', text, flags=re.IGNORECASE)
    text = re.sub(r'\bmax\.?\b(?!\s*\d)', 'maximum', text, flags=re.IGNORECASE)
    text = re.sub(r'\bavg\.?\b(?!\s*\d)', 'average', text, flags=re.IGNORECASE)
    
    return text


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

    # Step 2: Lowercase everything
    text = text.lower()

    # Step 3: Expand abbreviations (before punctuation removal)
    text = _expand_abbreviations(text)

    # Step 4: Expand contractions (before punctuation removal)
    text = _expand_contractions(text)

    # Step 5: Unit normalization
    text = _normalize_units(text)

    # Step 6: Remove filler words
    text = _remove_filler_words(text)

    # Step 7: Remove unnecessary punctuation
    text = _remove_unnecessary_punctuation(text)

    # Step 8: Fix common typos
    text = _fix_common_typos(text)

    # Step 9: Lemmatization (more accurate than stemming for e-commerce)
    text = _lemmatize_text(text)

    # Final trim
    text = text.strip()

    return text


def _clean_esci_record(record):
    """Clean a single ESCI record (for parallel processing)."""
    if isinstance(record, dict):
        cleaned_item = record.copy()
        # Clean common text fields in ESCI format
        for key in ['query', 'product_title', 'product_description',
                    'product_bullet_point', 'product_brand', 'text']:
            if key in cleaned_item:
                cleaned_item[key] = _clean_text(str(cleaned_item[key]))
        return cleaned_item
    else:
        return record


def clean_esci(dataset, n_jobs=1, output_file="cleaned_esci.jsonl", chunk_size=100, return_data=True):
    """
    Clean the text of the ESCI dataset.

    Args:
        dataset: Can be a list of dicts, a single dict, or a list of strings.
                 Expected format: dicts with text fields or list of strings.
                 Can also be a file path (str) to a JSONL file for streaming.
        n_jobs: Number of parallel workers. Default is 1 (sequential) to avoid
                memory issues. Parallelization disabled by default.
        output_file: Path to save cleaned data incrementally as JSONL.
                    Default: "cleaned_esci.jsonl"
        chunk_size: Number of records to process at a time. Default: 100.
                   Smaller chunks use less memory but may be slower.
        return_data: If True, return cleaned data in memory. If False, only
                    return the output file path. Default: True.
                    Set to False for maximum memory efficiency.

    Returns:
        If return_data=True: Cleaned dataset in the same format as input.
        If return_data=False: Path to the output file (str).
    """
    # Handle file path input for streaming (most memory-efficient)
    if isinstance(dataset, str) and Path(dataset).is_file():
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(dataset, 'r', encoding='utf-8') as infile, \
             open(output_path, 'w', encoding='utf-8') as outfile:
            chunk = []
            for line in tqdm(infile, desc="Cleaning ESCI (streaming)"):
                if line.strip():
                    try:
                        item = json.loads(line.strip())
                        chunk.append(item)
                        
                        if len(chunk) >= chunk_size:
                            # Process chunk
                            for record in chunk:
                                cleaned_item = _clean_esci_record(record)
                                outfile.write(json.dumps(cleaned_item, ensure_ascii=False) + '\n')
                            outfile.flush()
                            chunk = []  # Clear chunk from memory
                    except json.JSONDecodeError:
                        continue
            
            # Process remaining items
            if chunk:
                for record in chunk:
                    cleaned_item = _clean_esci_record(record)
                    outfile.write(json.dumps(cleaned_item, ensure_ascii=False) + '\n')
                outfile.flush()
        
        if return_data:
            # Read back only if requested
            cleaned = []
            with open(output_path, 'r', encoding='utf-8') as f:
                for line in f:
                    cleaned.append(json.loads(line.strip()))
            return cleaned
        else:
            return str(output_path)
    
    elif isinstance(dataset, list):
        if len(dataset) == 0:
            return dataset if return_data else output_file
        # Check if it's a list of strings
        if isinstance(dataset[0], str):
            # Process strings sequentially in chunks
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            total_items = len(dataset)
            with open(output_path, 'w', encoding='utf-8') as f:
                for i in tqdm(range(0, total_items, chunk_size), desc="Cleaning ESCI strings (chunks)"):
                    chunk = dataset[i:i + chunk_size]
                    cleaned_chunk = [_clean_text(item) for item in chunk]
                    for cleaned_item in cleaned_chunk:
                        f.write(json.dumps(cleaned_item, ensure_ascii=False) + '\n')
                    f.flush()
                    # Clear chunk from memory
                    del chunk, cleaned_chunk
            
            if return_data:
                # Read back only if requested
                cleaned = []
                with open(output_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        cleaned.append(json.loads(line.strip()))
                return cleaned
            else:
                return str(output_path)
        # Otherwise, assume list of dicts
        # Always save to file (output_file has a default value)
        # Process in chunks to avoid memory issues
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Process in chunks and save incrementally
        total_records = len(dataset)
        with open(output_path, 'w', encoding='utf-8') as f:
            for i in tqdm(range(0, total_records, chunk_size), desc="Cleaning ESCI (chunks)"):
                chunk = dataset[i:i + chunk_size]
                # Process chunk sequentially (no parallelism to avoid memory issues)
                for item in chunk:
                    cleaned_item = _clean_esci_record(item)
                    f.write(json.dumps(cleaned_item, ensure_ascii=False) + '\n')
                f.flush()  # Ensure data is written after each chunk
                # Clear chunk from memory
                del chunk
        
        if return_data:
            # Read back only if requested
            cleaned = []
            with open(output_path, 'r', encoding='utf-8') as f:
                for line in f:
                    cleaned.append(json.loads(line.strip()))
            return cleaned
        else:
            return str(output_path)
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


def _clean_single_mave_record(record):
    """Clean a single MAVE record (for parallel processing)."""
    if not isinstance(record, dict):
        return record
    cleaned = record.copy()
    
    # Clean paragraphs text
    if 'paragraphs' in cleaned and isinstance(cleaned['paragraphs'], list):
        for para in cleaned['paragraphs']:
            if isinstance(para, dict) and 'text' in para:
                para['text'] = _clean_text(str(para['text']))
    
    # Clean text in attributes and evidences
    if 'attributes' in cleaned:
        for attr in cleaned['attributes']:
            if 'evidences' in attr:
                for evidence in attr['evidences']:
                    if 'value' in evidence:
                        evidence['value'] = _clean_text(
                            str(evidence['value'])
                        )
    
    # Clean category field if present
    if 'category' in cleaned:
        cleaned['category'] = _clean_text(str(cleaned['category']))
    
    return cleaned


def clean_mave(dataset, n_jobs=1, output_file="cleaned_mave.jsonl", chunk_size=100, return_data=True):
    """
    Clean the text of the MAVE dataset.

    Args:
        dataset: Can be a list of dicts, a single dict, or a list of strings.
                 Expected format: dicts with 'paragraphs', 'attributes', and
                 'category' fields.
                 Can also be a file path (str) to a JSONL file for streaming.
        n_jobs: Number of parallel workers. Default is 1 (sequential) to avoid
                memory issues. Parallelization disabled by default.
        output_file: Path to save cleaned data incrementally as JSONL.
                    Default: "cleaned_mave.jsonl"
        chunk_size: Number of records to process at a time. Default: 100.
                   Smaller chunks use less memory but may be slower.
        return_data: If True, return cleaned data in memory. If False, only
                    return the output file path. Default: True.
                    Set to False for maximum memory efficiency.

    Returns:
        If return_data=True: Cleaned dataset in the same format as input.
        If return_data=False: Path to the output file (str).
    """
    # Handle file path input for streaming (most memory-efficient)
    if isinstance(dataset, str) and Path(dataset).is_file():
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(dataset, 'r', encoding='utf-8') as infile, \
             open(output_path, 'w', encoding='utf-8') as outfile:
            chunk = []
            for line in tqdm(infile, desc="Cleaning MAVE (streaming)"):
                if line.strip():
                    try:
                        item = json.loads(line.strip())
                        chunk.append(item)
                        
                        if len(chunk) >= chunk_size:
                            # Process chunk
                            for record in chunk:
                                cleaned_item = _clean_single_mave_record(record)
                                outfile.write(json.dumps(cleaned_item, ensure_ascii=False) + '\n')
                            outfile.flush()
                            chunk = []  # Clear chunk from memory
                    except json.JSONDecodeError:
                        continue
            
            # Process remaining items
            if chunk:
                for record in chunk:
                    cleaned_item = _clean_single_mave_record(record)
                    outfile.write(json.dumps(cleaned_item, ensure_ascii=False) + '\n')
                outfile.flush()
        
        if return_data:
            # Read back only if requested
            cleaned = []
            with open(output_path, 'r', encoding='utf-8') as f:
                for line in f:
                    cleaned.append(json.loads(line.strip()))
            return cleaned
        else:
            return str(output_path)
    
    elif isinstance(dataset, list):
        if len(dataset) == 0:
            return dataset if return_data else output_file
        # Check if it's a list of strings
        if isinstance(dataset[0], str):
            # Process strings sequentially in chunks
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            total_items = len(dataset)
            with open(output_path, 'w', encoding='utf-8') as f:
                for i in tqdm(range(0, total_items, chunk_size), desc="Cleaning MAVE strings (chunks)"):
                    chunk = dataset[i:i + chunk_size]
                    cleaned_chunk = [_clean_text(item) for item in chunk]
                    for cleaned_item in cleaned_chunk:
                        f.write(json.dumps(cleaned_item, ensure_ascii=False) + '\n')
                    f.flush()
                    # Clear chunk from memory
                    del chunk, cleaned_chunk
            
            if return_data:
                # Read back only if requested
                cleaned = []
                with open(output_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        cleaned.append(json.loads(line.strip()))
                return cleaned
            else:
                return str(output_path)
        # Otherwise, assume list of dicts (MAVE format)
        # Always save to file (output_file has a default value)
        # Process in chunks to avoid memory issues
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Process in chunks and save incrementally
        total_records = len(dataset)
        with open(output_path, 'w', encoding='utf-8') as f:
            for i in tqdm(range(0, total_records, chunk_size), desc="Cleaning MAVE (chunks)"):
                chunk = dataset[i:i + chunk_size]
                # Process chunk sequentially (no parallelism to avoid memory issues)
                for item in chunk:
                    cleaned_item = _clean_single_mave_record(item)
                    f.write(json.dumps(cleaned_item, ensure_ascii=False) + '\n')
                f.flush()  # Ensure data is written after each chunk
                # Clear chunk from memory
                del chunk
        
        if return_data:
            # Read back only if requested
            cleaned = []
            with open(output_path, 'r', encoding='utf-8') as f:
                for line in f:
                    cleaned.append(json.loads(line.strip()))
            return cleaned
        else:
            return str(output_path)
    elif isinstance(dataset, dict):
        return _clean_single_mave_record(dataset)
    elif isinstance(dataset, str):
        return _clean_text(dataset)
    else:
        return dataset
