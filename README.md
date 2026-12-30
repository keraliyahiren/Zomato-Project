# Zomato Restaurant Analysis & Customer Sentiment Segmentation

Exploratory data analysis, NLP and unsupervised machine learning on Zomato restaurant metadata and customer reviews.

## Objectives

- Find the most common cuisines and price points.
- Test whether restaurant cost is related to customer rating.
- Classify review sentiment.
- Group similar restaurants into segments.

## Data

Place both files in the same folder as the notebook:

| File | Contents |
|---|---|
| `Zomato Restaurant names and Metadata.csv` | Name, link, cost for two, collections, cuisines, timings |
| `Zomato Restaurant reviews.csv` | Restaurant, reviewer, review, rating, reviewer metadata, time, pictures |

After merging and removing 36 duplicates: **9,964 reviews of 100 restaurants**.

## Key findings (EDA)

| Finding | Value |
|---|---|
| Rated reviews with 4 stars or more | about 62% |
| 1-star reviews | 1,735 |
| Most common cost for two (by review count) | ₹500 |
| Most offered cuisines | North Indian (60 restaurants), Chinese (41) |
| Cost vs average rating | Pearson r = 0.42, Spearman rho = 0.38 (p < 0.001) |
| Highest average rating by cuisine | Mediterranean, 4.55 (few restaurants) |
| Listed in a Zomato collection vs not | median rating 3.75 vs 3.49 (p = 0.0035) |
| Negative vs positive review length | no significant difference (p = 0.071) |
| Photos attached: none vs 6+ | average rating 3.54 vs 4.08 |
| Peak review hour | 22:00 |

## Model results

### Restaurant segments (K-Means, k = 3)

| Segment | Restaurants | Cost for two | Avg rating |
|---|---|---|---|
| Budget, lower rated | 37 | ₹489 | 3.29 |
| Mainstream mid-to-upper | 56 | ₹1,073 | 3.68 |
| Top rated and consistent | 7 | ₹1,286 | 4.68 |

Silhouette 0.332, Davies-Bouldin 1.001, Calinski-Harabasz 50.38. The segments overlap. Hierarchical clustering (k = 2) scored Silhouette 0.377 but agreed weakly with K-Means (ARI 0.19).

### Sentiment (TF-IDF + Logistic Regression, 1,740 test reviews)

| Metric | Always "positive" | Logistic Regression | Tuned |
|---|---|---|---|
| Accuracy | 0.719 | 0.944 | 0.945 |
| Balanced accuracy | 0.500 | 0.934 | 0.930 |
| F1 (macro) | 0.418 | 0.931 | 0.932 |
| ROC-AUC | 0.500 | 0.980 | 0.983 |

Before tuning: negative-review recall 0.91, precision 0.89.

## What the models can and cannot do

- Review text is written together with the star rating, so the classifier **is not an early warning** of an unhappy customer. It may help sort comments that have no rating; this is untested.
- Segments use ratings and review behaviour, so a restaurant without reviews cannot be placed reliably.
- Train and test sets share restaurants, so results for a new restaurant may be lower.

## Method

1. **Cleaning:** type conversion, feature extraction, missing values, log transform for skewed features.
2. **Text processing:** contractions, lower-casing, punctuation and URL removal, stopwords (negations kept), stemming, TF-IDF.
3. **Hypothesis tests:** Spearman correlation and Mann-Whitney U.
4. **Segmentation:** K-Means and Agglomerative clustering on PCA features, compared with Silhouette, Davies-Bouldin and Calinski-Harabasz scores.
5. **Sentiment:** TF-IDF with Logistic Regression, tuned by 5-fold grid search on macro F1.

## How to run

```bash
pip install pandas numpy seaborn matplotlib plotly scikit-learn scipy nltk joblib jupyter
jupyter notebook Zomato_Restaurant_Analysis.ipynb
```

Choose **Run All**. The part-of-speech step downloads an NLTK tagger once and is skipped if it is unavailable.

The run saves `sentiment_model.joblib` and `restaurant_segments.joblib`.

## Repository contents

| File | Description |
|---|---|
| `Zomato_Restaurant_Analysis.ipynb` | Full analysis and models |
| `Zomato_Restaurant_Analysis.pptx` | Presentation of the findings |
| `README.md` | This file |

## Limitations

- Only 100 restaurants, so segments are indicative.
- Sentiment labels come from star ratings, not manual annotation; 3 to 3.5 star reviews are excluded.
- Correlation does not show that price causes higher ratings.

## Author

Hiren Keraliya: individual machine learning capstone project.
