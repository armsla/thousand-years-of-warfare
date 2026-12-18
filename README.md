# Thousand years of warfare predictor
Estimates the year of a war-related event from its description. Covers years 1000 to 2026. Built on 11,000 events from Wikidata and Wikipedia, comparing different approaches from a TF-IDF baseline to a fine-tuned transformer.

**[LIVE DEMO](https://thousand-years-of-warfare.streamlit.app/)**: runs Ridge and Logistic Regression models. DistilBERT is not included due to resource limitations.

| Model            | MAE (years) | Top-1 bin | Within 1 bin |
|------------------|-------------|-----------|--------------|
| Median baseline  | 169.5       | -         | -            |
| TF-IDF + Ridge   | 70.3        | -         | -            |
| TF-IDF + LogReg  | 52.3        | 80.4%     | 94.2%        |
| DistilBERT       | 34.2        | 83.0%     | 97.8%        |

## Data retrieval
- Source: Wikidata SPARQL (see data/fetch_events.py) for events and Wikipedia API (see data/fetch_text.py) for text describing the event.
- Classes fetched: battle, treaty, siege, coup, massacre.
- Raw result: ~11.5k war-related events, skewed toward year 1800 and above.

## Data processing (see data/build_dataset.py)
- Events with more than one year entry are dropped as ambiguous.
- Years and centuries are masked in text to prevent leakage into the model. This reduces reliance on explicit date searching within text.
- Final dataset is 11,127 events.
- Tested date leakage (see data/leakage_check.py) and confirmed the quality of the dataset.

## Baseline model (TF-IDF Ridge)
- 80/20 split stratified by era with fixed seed. Stratified split selected due to dataset having heavy skew toward recent eras.
- TF-IDF and Ridge regression on the year.
- Metric: expected year MAE overall and per era.
- Results: Overall MAE achieved with Ridge regression was 70.3. While the median-year baseline MAE is 169.5.
- Observed overall problems with Ridge shrinking predictions toward the mean year. Especially noticeable within the year range of 1000-1500.

## Classifier model (TF-IDF LogReg)
- Used the same stratified split.
- TF-IDF and Logistic regression over 9 bins (1000-1300, 1300-1500, 1500-1650, 1650-1750, 1750-1850, 1850-1915, 1915-1945, 1945-1990, 1990-2027)
- Metrics: top-1, within-1-bin, expected year MAE.
- Results: top-1 80.4%, within-1-bin 94.2%, overall MAE 52.3.
- Weakest era still the year range of 1000-1500.

## Transformer (Transfer learning DistilBERT)
- Used the same stratified split.
- Fine-tuned the DistilBERT model on 9 bins: 4 epochs, lr 3e-5, batch 8, max length 256.
- Results: top-1 83.0%, within-1-bin 97.8%, expected year MAE 34.2 (vs 52.3 for LogReg and 70.3 for Ridge).
- Year range 1000-1500 still the worst, but improved.

## Findings and limitations
- During a few hand-written tests, the fine-tuned DistilBERT model made bigger errors on narrative descriptions of an event compared to Wikipedia-styled text. This has not been tested systematically, but opens a door for further testing.
- Names and places are not masked in the training data, models may rely on them.
- The data is overall more skewed to recent centuries. Early medieval times suffer in quality due to this imbalance.

## How to run
```bash
pip install -r requirements-train.txt
```

The final dataset used is included, it is fine to skip this step:

```bash
python data/fetch_events.py
python data/fetch_text.py
python data/build_dataset.py
python data/leakage_check.py
```

Train the models and start the app (GPU recommended for the transformer):

```bash
python model/baseline.py
python model/classifier.py
python model/transformer.py

streamlit run app.py
```

## Data license
Text from Wikipedia (CC BY-SA 4.0), events from Wikidata (CC0).