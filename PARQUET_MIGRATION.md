# Parquet migration notes

## Required config.py path additions
Keep existing CSV constants for compatibility, and add:
```python
RAW_PARQUET = RAW_DIR / "customers.parquet"
LABELLED_PARQUET = LABELLED_DIR / "labelled.parquet"
```
Ensure `RAW_DIR` and `LABELLED_DIR` are the same directories used by existing `RAW_CSV` and `LABELLED_CSV` constants.

## Pipeline behavior
1. `generate_data_reviewed.py` writes `data/raw/customers.parquet`.
2. Updated `label_data.py` reads raw Parquet and writes labelled Parquet.
3. Updated `build_dataset.py` reads labelled Parquet (CSV fallback), creates MLX JSONL, and writes processed Parquet plus CSV compatibility exports.
4. Updated `evaluate.py` reads processed `test.parquet` first, with CSV fallback.
5. `features.py`, `serialize.py`, `rules.py`, and `predict.py` do not directly read/write pipeline data files, so their source is unchanged.

## Dependencies
`pyarrow` is required for Pandas Parquet I/O. It is already listed in the provided requirements.txt.

## Safety / execution
This is a code-only migration. No data generation, model training, baseline fitting, or evaluation was run. Preserve existing data files and use `--force` only when intentionally regenerating synthetic raw data.
