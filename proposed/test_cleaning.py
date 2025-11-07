"""
Test script for cleaning functions.

This script tests the cleaning pipeline with sample data
to ensure it works correctly for both ESCI and MAVE datasets.
"""
import json
import sys
import os

# Add the script's directory to Python path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cleaning import clean_esci, clean_mave, _clean_text


def test_text_cleaning():
    """Test basic text cleaning function."""
    print("=" * 60)
    print("Testing _clean_text function")
    print("=" * 60)

    test_cases = [
        "  blue cotton shirt for women  ",  # Whitespace
        "5 lbs of sugar",  # Unit normalization
        "um, like, you know, I want a red shirt",  # Filler words
        "This is great!!!",  # Excessive punctuation
        "shippng recieve seperate",  # Typos
        "running shoes for men",  # Lemmatization
    ]

    for text in test_cases:
        cleaned = _clean_text(text)
        print(f"\nOriginal: {text}")
        print(f"Cleaned:  {cleaned}")


def test_esci_cleaning():
    """Test ESCI dataset cleaning."""
    print("\n" + "=" * 60)
    print("Testing clean_esci function")
    print("=" * 60)

    # Sample ESCI data
    esci_sample = [
        {
            "query": "  blue cotton shirt for women  ",
            "product_title": "Nike Men's Dri-FIT T-Shirt",
            "product_description": "Comfortable 5 lbs cotton shirt",
            "product_brand": "Nike",
            "product_color": "blue",
        },
        {
            "query": "um, like, red leather jacket",
            "product_title": "Leather Jacket",
            "product_description": "Genuine leather, 2 ft length",
            "product_brand": "BrandX",
            "product_color": "red",
        },
    ]

    print("\nOriginal ESCI data:")
    for i, record in enumerate(esci_sample, 1):
        print(f"\nRecord {i}:")
        print(json.dumps(record, indent=2))

    print("\nCleaning ESCI data...")
    try:
        cleaned = clean_esci(esci_sample)
        print("\nCleaned ESCI data:")
        for i, record in enumerate(cleaned, 1):
            print(f"\nRecord {i}:")
            print(json.dumps(record, indent=2))
    except Exception as e:
        print(f"Error cleaning ESCI data: {e}")
        import traceback
        traceback.print_exc()


def test_mave_cleaning():
    """Test MAVE dataset cleaning."""
    print("\n" + "=" * 60)
    print("Testing clean_mave function")
    print("=" * 60)

    # Sample MAVE data
    mave_sample = [
        {
            "id": "B001",
            "category": "Shirts & Tops",
            "attributes": [
                {
                    "key": "Color",
                    "evidences": [
                        {"value": "blue", "pid": 0, "begin": 0, "end": 4},
                        {"value": "navy blue", "pid": 1, "begin": 10, "end": 19}
                    ]
                },
                {
                    "key": "Material",
                    "evidences": [
                        {"value": "cotton", "pid": 0, "begin": 5, "end": 11}
                    ]
                }
            ]
        },
        {
            "id": "B002",
            "category": "Shoes",
            "attributes": [
                {
                    "key": "Type",
                    "evidences": [
                        {"value": "running shoes", "pid": 0, "begin": 0, "end": 13}
                    ]
                }
            ]
        },
    ]

    print("\nOriginal MAVE data:")
    for i, record in enumerate(mave_sample, 1):
        print(f"\nRecord {i}:")
        print(json.dumps(record, indent=2))

    print("\nCleaning MAVE data...")
    try:
        cleaned = clean_mave(mave_sample)
        print("\nCleaned MAVE data:")
        for i, record in enumerate(cleaned, 1):
            print(f"\nRecord {i}:")
            print(json.dumps(record, indent=2))
    except Exception as e:
        print(f"Error cleaning MAVE data: {e}")
        import traceback
        traceback.print_exc()


def test_edge_cases():
    """Test edge cases."""
    print("\n" + "=" * 60)
    print("Testing edge cases")
    print("=" * 60)

    edge_cases = [
        "",  # Empty string
        "   ",  # Only whitespace
        "a",  # Single character
        "123 456",  # Numbers only
        "Hello!!! World???",  # Multiple punctuation
        "U.S.A. Dr. Smith",  # Abbreviations with periods
    ]

    for text in edge_cases:
        try:
            cleaned = _clean_text(text)
            print(f"\nOriginal: '{text}'")
            print(f"Cleaned:  '{cleaned}'")
        except Exception as e:
            print(f"\nError with '{text}': {e}")


def test_list_input():
    """Test cleaning with list of strings."""
    print("\n" + "=" * 60)
    print("Testing list of strings input")
    print("=" * 60)

    string_list = [
        "blue shirt",
        "red jacket",
        "green pants",
    ]

    print("\nOriginal list:")
    print(string_list)

    try:
        cleaned = clean_esci(string_list)
        print("\nCleaned list:")
        print(cleaned)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


def main():
    """Run all tests."""
    print("Starting cleaning function tests...")
    print("Note: Some tests may take time due to T5 model loading")
    print()

    try:
        # Test basic text cleaning
        test_text_cleaning()

        # Test ESCI cleaning
        test_esci_cleaning()

        # Test MAVE cleaning
        test_mave_cleaning()

        # Test edge cases
        test_edge_cases()

        # Test list input
        test_list_input()

        print("\n" + "=" * 60)
        print("All tests completed!")
        print("=" * 60)

    except KeyboardInterrupt:
        print("\n\nTests interrupted by user")
    except Exception as e:
        print(f"\n\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

