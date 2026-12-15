# Data, provenance and release checklist

Original uploaded data files are retained, unmodified. Primary dataset identified in the project history as https://huggingface.co/datasets/dffesalbon/dota-2-toxic-chat-data ; external development dataset identified in project history as a GOSU.ai Dota 2 chat subset. Published study *Efficient Toxicity Detection in Gaming Chats: A Comparative Study of Embeddings, Fine-Tuned Transformers and LLMs* describes GOSU labels as 0 clean, 1 mild toxicity, 2 strong toxicity (https://jdmdh.episciences.org/16579/pdf). This is secondary evidence, not confirmation of the annotation policy for the exact local files. The Hugging Face repository file listing does not establish matching label definitions or redistribution rights. Verify original data license, consent/privacy and annotation guidelines before public redistribution. This package is intended for private local use. Raw messages can contain offensive language.

Data audit is in results/data_audit.json. Existing expanded split was retained, not regenerated. The stronger-normalization overlap diagnostic is not a full near-duplicate or match-group audit. An independent test with verified labels and match grouping remains necessary. Do not publish raw or message-level predictions until rights and privacy are resolved.

## Cleanup log
- Excluded .git, .venv, editor settings, caches, outdated CNN/NN/vectorizer binary models and duplicate historical serialized estimators; the original upload remains intact.
- Preserved nonempty notebooks, historic charts/CSVs, synthetic dataset and original augmentation script. Original `GameTox_Final_Optimization.ipynb` and `logistic_regression.ipynb` were empty. Reconstructed benchmark code is not a recovery of these notebooks.
- Replaced original app with streamlined retro dashboard. Changed final default to dual normalization based on current CV. Trained all five pipelines from the supplied expanded split with scikit-learn 1.8.0.
- Syntax and model backend tested; Streamlit package not available in execution environment, so browser/UI rendering not verified. No live deployment. Offline HTML report included.
- Historical model outputs differ slightly from new retraining; preserve both rather than silently overwrite historical claims.
