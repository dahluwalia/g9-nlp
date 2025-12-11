## Libraries

```bash
pip install torch transformers datasets accelerate
```

Or

```bash
pip install -r requirements.txt
```

## Data and model link:
Link:
```
https://www.dropbox.com/scl/fi/bvbq5208b9533tzhkibn1/data_and_models.zip?rlkey=l5sb20q9gyur2395ydbkrig9n&st=8k1s03kl&dl=0
```

Make sure to download the data from link and extract the `mave-data` (data) and `output` (trained models) folders to the `question-answering` (current) folder. This means we should be able to access `question-answering/mave-data` and `question-answering/output`

## Step-by-Step Instructions

For the sake of testing basic functionality, we can create a small subset from all data. 
```bash
DATA_PATH=mave-data/splits
```

### 1. Create 10K Subset

```bash
python create_subset.py \
  --input_dir $DATA_PATH/all \
  --output_dir $DATA_PATH/subset_10k \
  --num_train 10000 \
  --num_eval 1000 \
  --num_test 1000
```
This should give you three json files in the output_dir (train.jsonl, test.jsonl, eval.jsonl).

### 2. Train Model on 10K Subset

```bash
python train.py \
  --train_file $DATA_PATH/subset_10k/train.jsonl \
  --eval_file $DATA_PATH/subset_10k/eval.jsonl \
  --model_name bert-base-uncased \
  --output_dir ./output/bert-10k \
  --num_train_epochs 3 \
  --per_device_train_batch_size 8 \
  --per_device_eval_batch_size 16 \
  --learning_rate 5e-5 \
  --logging_steps 50 \
  --eval_steps 250 \
  --save_steps 250
```

### 3. Evaluate on Test Set

After training, evaluate on the held-out test set:

```bash
python evaluate.py \
  --model_path ./output/bert-10k \
  --test_file $DATA_PATH/subset_10k/test.jsonl \
  --batch_size 16
```

### 4. Run Inference on New Data

```bash
python inference.py \
  --model_path ./output/bert-10k \
  --input_file $DATA_PATH/subset_10k/test.jsonl \
  --output_file predictions/test_predictions.jsonl \
  --confidence_threshold 0.5
```

### 5. Train on Full Dataset

**Caution: This will take several days. Don't run this if you only want to try the model**.

```bash
python train.py \
  --train_file $DATA_PATH/all/train.jsonl \
  --eval_file $DATA_PATH/eval.jsonl \
  --model_name bert-base-uncased \
  --output_dir ./output/bert-full \
  --num_train_epochs 3 \
  --per_device_train_batch_size 16 \
  --per_device_eval_batch_size 32 \
  --learning_rate 5e-5 \
  --logging_steps 500 \
  --eval_steps 5000 \
  --save_steps 5000 \
  --save_total_limit 2
```

## Question Answering Experiments

### Evaluation on MAVE shoes

This might take 40 minutes - 1 hour to run even with GPU:

```bash
DATA_PATH=mave-data/splits

python evaluate.py \
  --model_path ./output/bert-shoes \
  --test_file $DATA_PATH/subset_shoes/test.jsonl \
```

### Evaluate on the 10K example subset data (not limited to shoes category)

```bash
DATA_PATH=mave-data/splits

python evaluate.py \
  --model_path ./output/bert-10k \
  --test_file $DATA_PATH/subset_10k/test.jsonl \
```
