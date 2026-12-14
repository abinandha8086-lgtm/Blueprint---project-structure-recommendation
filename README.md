# Blueprint

Blueprint is a retrieval-augmented ML project design recommendation system. It converts a plain-English project idea into structured recommendations for:

- Task type
- Loss function
- Optimizer
- Evaluation metrics
- Framework
- Relevant entities such as dataset size, modality, compute, and data issues
- A runnable starter-code scaffold

Blueprint combines a fine-tuned DistilBERT multi-task classifier with a local ChromaDB retrieval system. RAG uses the collected repository and rule-based training sources as evidence, so no external LLM or API key is required.

## Project pipeline

1. Collect README and Python source information from permitted GitHub repositories.
2. Extract weak labels and create synthetic training rows.
3. Split the dataset by repository/template group to prevent overlap.
4. Train the shared-encoder multi-task model across fixed seeds.
5. Evaluate the final model against held-out real repositories.
6. Retrieve relevant source patterns with ChromaDB.
7. Generate framework guidance and a starter Python scaffold.

## Requirements

- Python 3.10 or newer
- Pip
- Linux, macOS, or Windows
- Internet access when collecting repositories or downloading model assets
- A GitHub personal access token is optional

## Setup

From the project root:

```bash
cd blueprint
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Create an optional `.env` file for a higher GitHub API limit:

```dotenv
GITHUB_TOKEN=your_token_here
```

## Build the data and model

Run the complete pipeline:

```bash
python collect.py
python build_data.py
python train.py
python evaluate.py
```

### Individual stages

Collect repository metadata and source files:

```bash
python collect.py
```

Build synthetic and real JSONL splits:

```bash
python build_data.py
```

Train the three-seed DistilBERT model:

```bash
python train.py
```

Evaluate the saved model and baselines:

```bash
python evaluate.py
```

## Build the retrieval index

Build or rebuild the local ChromaDB source index:

```bash
python build_rag_index.py
```

The index is stored locally under `rag_store/chroma/`. The retrieval vocabulary and source metadata are stored under `rag_store/`.

## Generate a recommendation

Use a plain-English description:

```bash
python predict.py "I have 2,000 chest X-ray images on one GPU; pneumonia cases are rare."
```

Interactive mode:

```bash
python predict.py
```

Generate a starter scaffold as well:

```bash
python predict.py --scaffold "I have 2,000 chest X-ray images on one GPU; pneumonia cases are rare."
```

The generated scaffold is written to:

```text
generated/starter.py
```

Disable retrieval for a prediction-only result:

```bash
python predict.py --no-rag "Predict weekly store demand from historical sales."
```

Example output fields:

- `task_type`
- `loss`
- `optimizer`
- `metrics`
- `entities`
- `recommendation.framework`
- `recommendation.rationale`
- `recommendation.citations`
- `recommendation.retrieved_sources`
- `starter_scaffold`

## Test the project

Run all tests:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

Run one test file:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -v tests/test_blueprint.py
```

Disabling plugin autoload avoids unrelated locally installed pytest plugins such as ROS testing plugins.

## Important output files

- `data/train.jsonl` — training rows
- `data/val.jsonl` — validation rows
- `data/test.jsonl` — held-out real-repository test rows
- `data/test_user_style.jsonl` — manually labelled style benchmark
- `models/blueprint/pytorch_model.bin` — saved model weights
- `models/blueprint/label_maps.json` — label mappings
- `models/blueprint/training.json` — seed and training metadata
- `models/blueprint/results.json` — evaluation metrics and baselines
- `rag_store/chroma/` — persistent ChromaDB index
- `generated/starter.py` — generated starter code

View final evaluation results:

```bash
cat models/blueprint/results.json
```

With `jq`:

```bash
jq '.decisions, .test_user_style, .entity_f1' models/blueprint/results.json
```

## Model design

- DistilBERT shared encoder
- Separate task, loss, optimizer, metric, and entity prediction heads
- AdamW training
- Learning rate `3e-5`
- Eight epochs
- Early stopping
- Fixed seeds `42`, `43`, and `44`
- Repository/template-safe data splitting
- Sigmoid metric prediction
- BIO entity tagging
- TF-IDF and majority baselines

## Retrieval design

The RAG module is deterministic and LLM-free:

- Source documents come from collected repositories and synthetic rule rows.
- Text is represented using scikit-learn hashing vectorization.
- Dense vectors are stored and queried through persistent ChromaDB.
- Repository URLs are returned as citations where available.
- Framework recommendations use task and data cues.
- Starter code is generated with a deterministic template.

No embedding API, cloud database, or external generative model is used.

## Verified results

The existing held-out real-repository run reports:

- Task accuracy: `76.79%`
- Task macro-F1: `68.19%`
- Loss accuracy: `75.00%`
- Optimizer accuracy: `100.00%`
- Metric subset accuracy: `64.29%`
- Entity seqeval F1: `49.62%`

The test split contains real repositories only. Synthetic rows are used only for training and validation. Scores remain limited by the weak-label process, source data quality, and small test set.

