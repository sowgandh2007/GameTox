# Learn the new parts before presenting

## 1. What you already worked on
Your uploaded project contains EDA, class imbalance analysis, word and character TF-IDF, Naive Bayes, neural networks, logistic regression, model comparison results, Extra Trees, class balancing and augmentation experiments. Some earlier code was already AI-assisted. The original final optimization and logistic-regression notebooks were empty (zero bytes); only their available artifacts survive in this package.

## 2. What was added during the cleanup
| Addition | File | Why it matters |
|---|---|---|
| Normalization | src/features.py | Recover spelling patterns without an LLM |
| Parallel features | src/train.py | Preserve original text while also looking at normalized text |
| Reproducible training | src/train.py | Fixed folds, seed, fitted pipelines and separate development metrics |
| Inference | src/predict.py | Same model and preprocessing for single and batch messages |
| Dashboard | app.py | Interactive local demo, not a live moderation service |
| Tests | tests/test_pipeline.py | Verify expected behavior and basic isolation |
| Benchmark reconstruction | experiments/benchmark.py | Recreate the broad algorithm comparison; not exact original notebook |
| Documentation | README.md and presentation.html | Explain evidence, limitations and AI assistance |

## 3. Understand each step
**Normalization:** `normalize()` first lowercases and Unicode-normalizes text. Regex joins dotted characters, translates selected digits inside mixed letter/digit tokens, and collapses 3+ repeated letters to two. `n.0.0.b` becomes `noob`; `gg 123` keeps 123. `p1` could be changed incorrectly, so this is a heuristic, not a universal decoder.

**FeatureUnion:** Two independently fitted character TF-IDF vectorizers transform the same message. One sees raw text; the other sees normalized text. Their sparse matrices are concatenated horizontally. Each channel has at most 3,000 features, and chi-square retains half of the combined features. Keeping both channels avoids throwing away original evidence.

**Chi-square:** Measures association of each nonnegative feature with class labels; high scores may indicate useful discriminative patterns. Frequency-based vocabulary limiting does not use labels. With fractional TF-IDF, treat chi-square as a ranking heuristic rather than a formal hypothesis test.

**Extra Trees:** Each tree randomly samples candidate features and thresholds, chooses the best candidate by impurity decrease, and recursively partitions the data. Gini impurity = 1 − sum(p_c²). Extra Trees averages leaf probabilities across trees; predicted class is the largest average. More randomness can reduce correlation and variance, but doesn't guarantee better accuracy.

**Cross-validation:** Three stratified folds are formed from training only. Every fold fits its own vocabulary, chi-square selector and estimator. The separate validation and external sets are evaluated after fitting. Because all these data were inspected historically, the results are exploratory. A fresh test must be collected and locked before future tuning.

**Augmentation:** The robust model alters 45% of training messages (seed 42) with vowel repetition, leetspeak, or punctuation. Each modified message inherits its original label. No evaluation messages are used to create the augmentation. In a stress test, only messages changed by a transformation are scored; clean and distorted F1 use the same subset.

**Metrics:** Recall = TP/(TP+FN). Precision = TP/(TP+FP). F1 is their harmonic mean. Macro F1 averages each class's F1 equally. A model can have high accuracy and still miss most of a minority class. The dual model does not resolve low class-2 recall.

**Serialization:** Joblib stores the fitted pipeline including TF-IDF vocabulary, feature selector and classifier; this prevents training and inference mismatches. Versions matter; never load untrusted serialized files.

## 4. A practical self-study exercise
1. Run `python -m unittest discover -s tests -v`. Open features.py and predict the normalization of five messages before running them.
2. Explain why the raw channel is retained. Try a legitimate username and see where the heuristic fails.
3. Open results/evaluation.csv and compute class-2 recall from results/confusion.csv yourself. Compare validation and external development.
4. Change the repetition rule in a copy of the project, retrain, and compare results without choosing only favorable metrics. Do not call this a final test.
5. Explain the new pipeline aloud without reading this guide. Then implement one small improvement independently and write a test for it.

## 5. Questions you should be able to answer
- Why can 79% accuracy coexist with poor class-2 recall?
- Why does `max_features` differ from chi-square?
- Why preserve raw and normalized features rather than simply normalize everything?
- Why must feature selection be inside cross-validation?
- What does the 17.20 pp train/validation gap tell you, and what does it not prove?
- Why did synthetic class-2 augmentation fail? (We observed a decline; repetitive template distribution is a hypothesis, not a verified cause.)
- What tradeoff would justify choosing logistic regression over Extra Trees?
- How would you obtain a genuinely independent evaluation dataset?

## 6. Present honestly
Suggested wording: “I developed GameTox as an AI-assisted learning project. I explored model and feature comparisons and evaluated robustness to spelling distortions. ChatGPT assisted with the final implementation and packaging, including dual-channel normalization. I can explain the methodology and limitations.” Do not imply the final code was entirely authored independently, that labels are fully verified, or that the system is production-ready.
