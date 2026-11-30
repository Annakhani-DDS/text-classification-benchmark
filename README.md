# Text Classification Benchmark: 5 Feature Methods × 4 Algorithms

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Annakhani-DDS/text-classification-benchmark/blob/main/Text_Classification_Benchmark.ipynb)

A controlled comparison of how the way text is turned into numbers affects classification, on the 20 Newsgroups dataset.

- **Feature methods:** CountVectorizer, TF-IDF, Word2Vec, Doc2Vec, FastText
- **Algorithms:** Multinomial Naive Bayes, Logistic Regression, Linear SVM, Decision Tree
- **Two settings:** 2 unrelated categories (space vs hockey), then all 20 categories
- Headers, footers and quoted replies are removed, as the scikit-learn docs recommend, so models learn topics rather than names and e-mail addresses.

## Results (test-set accuracy)

| Setting | Best configuration | Accuracy | Macro F1 |
|---|---|---|---|
| 2 categories | TF-IDF + Logistic Regression | 0.957 | 0.957 |
| 20 categories | **TF-IDF + Linear SVM** | **0.685** | **0.674** |

Mean accuracy on all 20 categories, by feature method: TF-IDF 0.599 · CountVectorizer 0.538 · FastText 0.346 · Word2Vec 0.346 · Doc2Vec 0.338 (embedding results vary slightly between runs).

**Takeaways**
- TF-IDF with a linear model wins: topics are separated by specific keywords, and TF-IDF up-weights rare, informative words.
- Averaged word embeddings trained on this small corpus lose a lot of information.
- A single decision tree is the weakest model on high-dimensional sparse text.
- Multinomial Naive Bayes is not applicable to embeddings, which contain negative values.

## Bias note

20 Newsgroups is a set of real 1990s forum posts, some of them biased or inflammatory. This model is for topic classification only and should not be reused for content moderation or text generation without a bias review.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook Text_Classification_Benchmark.ipynb
```

The dataset downloads automatically through scikit-learn. A full run takes about 3 minutes on a laptop CPU.

---
Course project, AASD 4004 Machine Learning II, George Brown Polytechnic (Fall 2026). Author: Farideh (Anna) Khani, DDS.
