# HybridGNN Bot Detection

A social bot detection pipeline built with PyTorch Geometric and custom TwiBot dataset processing.

## Structure

- `bot_detection/`
  - `main.py`: end-to-end training and evaluation pipeline
  - `data_loader.py`: custom TwiBot data ingestion and graph construction
  - `feature_engineering.py`: graph-based feature augmentation
  - `model.py`: `SimpleGNN` and `HybridGNN` model definitions
  - `trainer.py`: training loop with early stopping
  - `evaluator.py`: evaluation metrics and ROC curve plotting
  - `explainability.py`: node-level explanation using `GNNExplainer`
  - `app.py`: Streamlit demo interface

## Dependencies

Install dependencies with:

```bash
pip install -r bot_detection/requirements.txt
```

## Usage

Train the model:

```bash
cd bot_detection
python main.py --data_dir ../Twibot-20 --model hybrid
```

Run the Streamlit app:

```bash
cd bot_detection
streamlit run app.py
```

## Notes

- `hybrid_model.pt` is a saved checkpoint and should generally be excluded from GitHub uploads if it is large.
- Add dataset files separately if needed, or store them outside the repository.
