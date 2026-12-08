# Content-based model

Genre item-kNN rating predictor, evaluated on the pipeline's train/test splits
(see `data_pipeline/READ ME.md` to build `processed/` first).

## Run

```
python3 content_based.py --processed ../data_pipeline/processed --sizes 1000000 --k 20 --lam 10
```

To explain one prediction (the micro demo on slide 9):

```
python3 demo.py --user 122980 --movie 296 2>/dev/null
```

## AI Disclosure

AI coding agents (Claude Code and Cursor agent) were used to read the existing repo,
write the code in this folder and the data_pipeline fixes, run the experiments, and review results.
Model design decisions (similarity, prediction formula, fallbacks, evaluation rows) were made by us.
Predictions were validated against an independent pandas implementation on the full 1M
test split (max abs difference 2e-7) and compared against a user-mean baseline.
