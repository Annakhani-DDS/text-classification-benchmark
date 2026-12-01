# Text Classification Benchmark: 5 Feature Methods × 4 Algorithms, plus Tuning and Pretrained Embeddings

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Annakhani-DDS/text-classification-benchmark/blob/main/Text_Classification_Benchmark.ipynb)

A controlled comparison of how the way text is turned into numbers affects classification, on the 20 Newsgroups dataset.

- **Part 1 (original benchmark):** CountVectorizer, TF-IDF, Word2Vec, Doc2Vec and FastText features × Multinomial Naive Bayes, Logistic Regression, Linear SVM and Decision Tree, on 2 categories and on all 20.
- **Part 2 (improvements):** hyperparameter tuning with cross-validation, pretrained GloVe and sentence-transformer embeddings, an optional fine-tuned DistilBERT (GPU only), bootstrap confidence intervals and error analysis.
- Headers, footers and quoted replies are removed, as the scikit-learn docs recommend, so models learn topics rather than names and e-mail addresses.

## Results (all 20 categories, official test set of 7,532 posts)

| Model | Accuracy | Macro F1 | Macro F1 95% CI |
|---|---|---|---|
| **Before:** Part 1 best, TF-IDF + Linear SVM | 0.6851 | 0.6743 | 0.663 – 0.685 |
| **After:** tuned TF-IDF + Linear SVM | **0.7132** | **0.6985** | 0.688 – 0.709 |
| Tuned TF-IDF + Logistic Regression | 0.6952 | 0.6840 | 0.673 – 0.694 |
| MiniLM sentence embeddings (`all-MiniLM-L6-v2`) + Logistic Regression | 0.6650 | 0.6532 | – |
| Pretrained GloVe 300d (averaged) + Logistic Regression | 0.6178 | 0.6040 | – |
| DistilBERT fine-tuned | optional, runs only on a GPU; not in these results | | |

Confidence intervals come from 1,000 bootstrap resamples of the test set (shown for the top 5 models). All settings were chosen by 3-fold cross-validation on the training set only.

**Takeaways**
- **Tuning gave a small but real gain** (+2.4 points macro F1; the 95% intervals do not overlap). The best SVM uses single words and word pairs, no vocabulary cap, `max_df=0.5`, `sublinear_tf=True` and `C=1`. In cross-validation, word pairs added only about 0.002, so most of the gain probably comes from removing Part 1's 20,000-word cap (not tested separately).
- **Pretrained embeddings beat the embeddings trained from scratch in Part 1** (macro F1 about 0.41 → 0.60–0.65) but **still lose to TF-IDF**: newsgroup topics are decided by specific keywords, which averaging blurs. MiniLM read only the first 128 word pieces of each post, to keep the CPU run short.
- **Most errors are between overlapping groups:** talk.politics.guns vs talk.politics.misc, the three religion groups, and the PC-hardware / Windows / graphics groups. The weakest class is talk.religion.misc (F1 0.333).

### Part 1 (original benchmark)

| Setting | Best configuration | Accuracy | Macro F1 |
|---|---|---|---|
| 2 categories | TF-IDF + Logistic Regression | 0.957 | 0.957 |
| 20 categories | TF-IDF + Linear SVM | 0.685 | 0.674 |

Averaged word embeddings trained on this small corpus score far lower (accuracy 0.4238 at best, Word2Vec + Logistic Regression), and a single decision tree is the weakest model on high-dimensional sparse text. Multinomial Naive Bayes is not applicable to embeddings, which contain negative values.

## Bias note

20 Newsgroups is a set of real 1990s forum posts, some of them biased or inflammatory. This model is for topic classification only and should not be reused for content moderation or text generation without a bias review. The example posts shown in the notebook's error analysis come from the computer groups, and e-mail addresses and quote attributions are hidden.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook Text_Classification_Benchmark.ipynb
```

The dataset and pretrained models download automatically. The whole notebook runs in about 10–11 minutes on a 2-core CPU. All random steps are seeded, and the gensim embeddings are trained with a single worker thread, so two runs give identical results. To include DistilBERT, run it in Colab with a GPU (*Runtime → Change runtime type → T4 GPU*); fine-tuning then adds roughly 10–15 minutes.

---
Course project, AASD 4004 Machine Learning II, George Brown Polytechnic (Fall 2026). Author: Farideh (Anna) Khani, DDS.
