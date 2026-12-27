# Explainable Email Threat Detection

A local Streamlit application and research notebook for screening pasted messages, original `.eml` files and individual URLs. The app combines a text classifier with link and sender checks, then shows a verdict, contributing scores and recommended actions.

**Research prototype.** A low score cannot establish that a message is safe. The application does not scan attachments. The baseline distinguishes phishing from legitimate mail and excludes the separate spam class.

[Research notebook](Mail_Spam_Detection.ipynb) · [Validation results](validation.csv) · [Holdout results](holdout.csv) · [Dataset audit](audit.csv)

## Quick start

Use Python 3.11. Run these commands from the repository root in Windows PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Web.cmd
```

Choose **URL** to try the offline rules immediately. Email screening requires the local training step below. On macOS or Linux, use `python3.11 -m venv .venv`, activate it with `source .venv/bin/activate`, install the requirements and run `python -m streamlit run app.py --server.address localhost`.

## Data and training

Download the three datasets from their publishers. Extract each into the indicated directory. Keep only these six CSV files inside the archive folders.

| Directory | Dataset | Expected files |
|---|---|---|
| `archive` | [A. Sharma, The Biggest Spam Ham Phish Email Dataset](https://www.kaggle.com/datasets/akshatsharma2/the-biggest-spam-ham-phish-email-dataset-300000) | `df.csv` |
| `archive (1)` | [T. Ahmed, EduPhish](https://www.kaggle.com/datasets/tanvirahmed0981/education-targeted-phishing-email-dataset) | `EduPhish_Kaggle_Package/eduphish_dataset.csv` |
| `archive (2)` | [F. Greco, Human-LLM generated phishing-legitimate emails](https://www.kaggle.com/datasets/francescogreco97/human-llm-generated-phishing-legitimate-emails) | `legit.csv` and `phishing.csv` under both `human-generated/` and `llm-generated/` |

By default the scripts look in the repository root. If the archives are elsewhere, set `MAIL_DATA_DIR` to their parent folder in the same terminal. Replace the example path with your own.

```powershell
$env:MAIL_DATA_DIR = 'D:\Mail_Spam_Detection'
.\.venv\Scripts\python.exe train.py
.\Web.cmd
```

Training writes `content.joblib` and refreshes the CSV reports. Only load locally trained or trusted Joblib files. The repository excludes email corpora and trained weights. Each dataset remains subject to its publisher's terms.

## Evidence and verdicts

| Signal | Weight | Method |
|---|---:|---|
| Content | 40% | TF-IDF with the classifier selected by validation F1 |
| URL | 30% | Highest rule score among the first 100 links |
| Sender | 15% | Lookalike domains, encoded names and Reply-To differences |
| Authentication | 15% | Limited evidence from trusted SMTP context or aligned DKIM with a policy record |

The engine divides the weighted sum by the available weight. A sender or URL score of 70 or higher raises the overall score to at least 30. **Safe** covers 0–29, **Suspicious** covers 30–69 and **Malicious** covers 70–100. Coverage shows the weight available for analysis. The score is a heuristic, not a probability of harm.

The [scanner](scanner.py) does not open submitted links. Optional DNS and RDAP requests disclose queried domains to external services. SPF needs trusted SMTP data supplied through the Python API. DKIM checks the first signature. DMARC checks only exact DKIM alignment and the presence of a direct policy record. RDAP redirects are not followed.

## Preliminary benchmark

The [data pipeline](dataset.py) samples up to 1,500 records per source and class with seed 42. It removes repeated and conflicting text fingerprints before a stratified 70/15/15 split. Related templates may still overlap. Both synthetic files contain raw label 1, so their filenames determine the phishing target.

| Selected model | Precision | Recall | F1 |
|---|---:|---:|---:|
| Calibrated linear SVM · validation | 97.89% | 97.89% | 97.89% |
| Held-out test | 96.23% | 98.08% | 97.14% |
| Synthetic test | 51.21% | 97.60% | 67.17% |

These scores measure the **content classifier only**. Low synthetic precision indicates frequent false alarms. Avoid automatic blocking based on this benchmark.

[Training](train.py) compares Multinomial Naive Bayes, logistic regression, linear SVM, decision tree, random forest, XGBoost and LightGBM. [Feature importance](importance.csv) comes from the random forest. LIME explains individual text predictions in the notebook.

## Optional experiments

Run `Notebook.cmd` on Windows or `python -m jupyterlab Mail_Spam_Detection.ipynb` in an activated environment. The notebook trains the baseline when the model is missing.

- **Neural models** — Install `python -m pip install -r neural-requirements.txt` in the activated environment. Set `DEEP` in the notebook to one model at a time. [Neural experiments](neural.py) cover GloVe with BiLSTM and attention, BERT, RoBERTa, ModernBERT, DeBERTa-v3 and DistilBERT. The default limit is 256 tokens. Downloads and checkpoints can take several GB. Transformer runs include Integrated Gradients. No neural benchmark is reported here.
- **URL and sender models** — Provide independently labeled `url_labels.csv` or `sender_labels.csv` with columns `value,label` and optional sender column `reply`. Use 0 for benign and 1 for harmful. The notebook trains domain-grouped XGBoost models and displays SHAP explanations. Saved models replace the corresponding rules.

## Smoke tests

After training, run these commands inside the activated environment.

```shell
python test_app.py
python test_structured.py
```

The first exercises Streamlit text and URL inputs. The second uses temporary synthetic fixtures to check XGBoost and SHAP integration. Fixture scores do not measure real-world accuracy.

## Research credit

The synthetic benchmark accompanies F. Greco, G. Desolda, A. Esposito and A. Carelli, “[David versus Goliath: Can Machine Learning Detect LLM-Generated Text? A Case Study in the Detection of Phishing Emails](https://ceur-ws.org/Vol-3731/paper41.pdf),” ITASEC, 2024.
