# E-commerce Attribute Extraction

This repository explores approaches to extract structured attributes from e-commerce product queries and descriptions.

## Repository Structure

- **bert-crf/** - BERT-CRF implementation for sequence labeling on CoNLL2003 and MAVE datasets
- **bert-crf-mave-shoes/** - BERT-CRF with synthetic data augmentation for MAVE shoes to address class imbalance
- **question-answering/** - Attribute extraction formulated as question answering with category context
- **proposed/** - Data cleaning pipelines and query cleaning experiments

## Methods

We explored three approaches to attribute extraction:

1. **Query Cleaning** - Preprocessing with stemming, filler word removal, and typo correction (abandoned due to loss of contextual information)
2. **Sequence Labeling (BERT-CRF)** - Token-level classification with CRF layer, enhanced with synthetic data generation for rare attributes
3. **Question Answering** - Given category and attribute as question, extract value from product text using BERT token classification

## Documentation

Attribute Analysis: https://docs.google.com/document/d/1tLCIXJ0VjJ1d-sNjNJcmSnHJVjcN6dJ_YQQyb8xtur0/edit?usp=sharing

## Getting Started

See individual folder READMEs for detailed setup and usage instructions.
