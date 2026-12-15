# JRBA – AI/ML Developer Practical Assessment

## Project overview
This project completes the Malligai Fibernet assessment: customer data cleaning and exploration, churn model comparison and fairness checks, support-ticket text classification, and tested ML helper functions. The supplied CSV files are kept unchanged in `data/`.

## Technologies
Python 3.10–3.13, pandas, scikit-learn, matplotlib, pytest, Git and GitHub Actions.

## Project structure
```text
jrba-aiml-<RegisterNumber>/
├── data/ (customers.csv, tickets.csv)
├── prep.py
├── train.py
├── tickets.py
├── ml_utils.py
├── MODEL_CARD.md
├── BUGS.md
├── README.md
├── requirements.txt
├── .gitignore
├── tests/test_ml.py
└── .github/workflows/tests.yml
```

## Installation and virtual environment
Run commands from this repository's top-level folder.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On macOS/Linux, activate with `source .venv/bin/activate`.

## Run the project
| Command | Purpose |
|---|---|
| `python prep.py` | Clean customers, print the four summary lines, and create EDA charts in `out/`. |
| `python train.py` | Compare churn models, run cross-validation and fairness checks, and write `out/metrics.json` and `MODEL_CARD.md`. |
| `python tickets.py "<ticket text>"` | Train the ticket model on the supplied ticket data and classify the text. |

Run automated tests with:
```powershell
python -m pytest -v
```

## Outputs and submission notes
Generated files are written to `out/`, which is ignored by Git. Do not commit `.venv/`, `out/`, or saved model files. Replace `register-number` in the folder/repository name with your actual register number before publishing. GitHub Actions runs the same pytest command on pushes and pull requests.

## Assessment evidence drafts
`REPORT_DRAFT.md` contains the report content based on the local runs. Replace the repository placeholder and add genuine terminal and GitHub Actions screenshots after publishing. `AI_LOG_TEMPLATE.csv` is a starter only: fill remaining rows with prompts you actually typed and checks you actually performed; do not invent interactions.
