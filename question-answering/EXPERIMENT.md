# Question Answering Experiment

## Data prereqs

Make sure you have downloaded the necessary data and trained models. After downloading the file, extract the `mave-data` and `output` folders to the `question-answering` folder.

Link:

## Evaluation

## Evaluation on MAVE shoes

This might take 40 minutes - 1 hour to run even with GPU:

```bash
DATA_PATH=mave-data/splits

python evaluate.py \
  --model_path ./output/bert-shoes \
  --test_file $DATA_PATH/subset_shoes/test.jsonl \
```

## Evaluate on the 10K example subset of all categories

```bash
DATA_PATH=mave-data/splits

python evaluate.py \
  --model_path ./output/bert-10k \
  --test_file $DATA_PATH/subset_10k/test.jsonl \
```