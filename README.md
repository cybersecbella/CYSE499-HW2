Goal: build a sentiment classifier for movie reviews
Train on train.csv
Test on public_test.csv and store predictions in public_test_predictions.csv

Small training data (240) gives these issues:
- overfitting,
- class imbalance,
- evaluation tokens not shown in the training data
- RLHF has length bias 

Fixes are discussed in stage1_notebook.ipynb
TLDR: 
- frozen encoder:  all-MiniLM-L6-v2, frozen, max_seq_length=256, normalized embeddings.
- logistic regression

2 models choices: 1) TF-IDF + Logistic regression 2) Frozen pretrained sentence encoder (all-MiniLM-L6-v2) + class-weighted logistic regression

hyperparameters used: 5-fold stratified CV (stratified, shuffled, seed 42) on macro-F1, logistic regression with L2 penalty, class_weight="balanced", L-BFGS solver (scikit-learn's default), max_iter=2000, full batch

To run it, run cells in iptnb file or 
```
python predict.py public_test.csv public_test_predictions.csv
```

Please ignore sentiment_utils and predict.py, integrated this code into stage1_notebook.ipynb.
