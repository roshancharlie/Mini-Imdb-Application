# Review sentiment

Shipped: **gold + SST-2 train + distilled both** (1.0 MB). Teacher-labelled: {'reviews': 30000, 'sentences': 120000}.

| shipped numpy model | n | accuracy | ms/text |
|---|---|---|---|
| IMDb test | 25000 | 0.8942 | 0.23 |
| SST-2 validation | 872 | 0.8475 | 0.04 |

Teachers on the same full sets (GPU/CPU, 254 head+tail tokens):

| teacher | labels | IMDb test | SST-2 val |
|---|---|---|---|
| aychang/roberta-base-imdb | reviews | 0.9442 | 0.8773 |
| distilbert/distilbert-base-uncased-finetuned-sst-2-english | sentences | 0.8904 | 0.9106 |

Student variants (C and teacher weight picked on held-out train data, never on test; brackets are
the 95% paired bootstrap of the difference from the same setup without a teacher):

| variant | C | weight | dev | IMDb test | SST-2 val |
|---|---|---|---|---|---|
| gold only (IMDb train) | 16 | - | 0.8202 | 0.9039 | 0.7764 |
| gold + distilled reviews | 4 | 0.5 | 0.8353 | 0.9127 [+0.007, +0.011] | 0.7936 [+0.002, +0.033] |
| gold + distilled sentences | 16 | 0.5 | 0.8625 | 0.8850 [-0.022, -0.015] | 0.8326 [+0.029, +0.084] |
| gold + distilled both | 16 | 0.5 | 0.8650 | 0.8938 [-0.013, -0.007] | 0.8360 [+0.032, +0.086] |
| distilled only | 4 | 1 | 0.8602 | 0.8844 [-0.023, -0.016] | 0.8383 [+0.034, +0.091] |
| gold + SST-2 train, no teacher | 4 | - | 0.8667 | 0.8946 | 0.8165 |
| gold + SST-2 train + distilled both | 4 | 0.5 | 0.8784 | 0.8942 [-0.003, +0.002] | 0.8475 [+0.013, +0.049] |

Two seeds (refit on random 80% of gold rows and labelled pool), IMDb test / SST-2 val:

- gold only (IMDb train): 0.9024 / 0.7695, 0.9011 / 0.7798
- gold + distilled both: 0.8938 / 0.8326, 0.8950 / 0.8417
- distilled only: 0.8839 / 0.8314, 0.8856 / 0.8314
- gold + SST-2 train + distilled both: 0.8938 / 0.8532, 0.8931 / 0.8509

Not used as teachers: lvwerra/distilbert-imdb (0.900 on 500 test reviews, below the student);
SiEBERT (its pooled training data includes IMDb).

# Mood

ROC AUC against genre-derived labels, from the description alone (95% paired bootstrap):

| mood | titles | keyword lexicon | bge prototypes | bge - lexicon |
|---|---|---|---|---|
| light | 6578 | 0.593 | 0.715 | [+0.114, +0.128] |
| tense | 2937 | 0.650 | 0.785 | [+0.126, +0.146] |
| dark | 1769 | 0.662 | 0.752 | [+0.078, +0.104] |
| uplifting | 1749 | 0.488 | 0.569 | [+0.070, +0.095] |
