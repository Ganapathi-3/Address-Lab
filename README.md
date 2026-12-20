# Address Lab

A property type classifier for messy address text. Enter one address to see what drove the prediction, or upload a CSV and review the rows where the model was least certain.
[![Live Demo](https://img.shields.io/badge/Live_Demo-Visit_Application-087566?style=for-the-badge)](https://address-lab-ganapathi.aganapathigopal.chatgpt.site)

**Python 3.12 · scikit-learn · FastAPI · Streamlit · Docker Compose**

![Single address with confidence, all five class scores and supporting words](docs/dashboard.png)

[Batch results](docs/batch.png) · [Evaluation report](docs/model-report.png) · [Mobile view](docs/mobile.png) · [Sample data](examples/addresses.csv)

## Try the demo

On Windows, extract the ZIP, open the folder containing this README and double-click **start_windows.bat**. You need Python 3.12 and the `py` launcher. The script creates a project environment, installs packages on the first run and starts both services. Keep the terminal open.

Open the [dashboard](http://127.0.0.1:8501) or [interactive API docs](http://127.0.0.1:8000/docs). Stop both services with **Ctrl+C** in the terminal.

1. In **Single address**, compare **Flat** and **Unclear**. The flat scores about 93.1%. The phrase “Unit 12, Pine Square” scores about 57.2% for its top class and gets a review flag.
2. In **Batch CSV**, choose **Run sample**. The 12 fictional addresses include three flagged rows. Turn on **Show only rows for review** to inspect them.
3. Choose **Download all results** for scores and flags, or **Labels only** for a two-column CSV. The filter only affects the preview. Both downloads keep every input row.
4. In **Model report**, look at the commercial row. The model often reads “office tower” as a residential tower.

The demo generates its own fictional data. No key, external prediction service or training download is required. For an existing trusted scikit-learn pipeline, follow the [local model guide](docs/local-model.md).

## Run from a terminal

Choose one of the following options. Run commands from the directory containing `run.py`.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py --open
```

### Linux or macOS

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py --open
```

### Docker Compose

With the Docker engine running, start the two containers. The dashboard waits for the API health check.

```bash
docker compose up --build
```

Open [Address Lab](http://127.0.0.1:8501). To remove the two containers, run `docker compose down` in a second terminal in the same folder.

## Working with CSV files

Use UTF-8, include the two required headers, and quote addresses that contain commas or line breaks.

```csv
id,property_address
001,"Flat 204, Cedar Heights, Lakeview Road"
002,"Shop 12, Coral Market, West Grove"
003,"Unit 12, Pine Square"
```

After uploading a file, wait for **Ready to classify** and check the row count. Then select **Classify file**. If you replace the file, the previous result clears and the app validates the replacement.

The limit is **5,000 records and 2 MiB** per upload. An address needs at least one letter or digit and may contain up to 500 characters. IDs must contain 1–128 characters with at least one non-space character. IDs beginning with a spreadsheet formula prefix (`=`, `+`, `-`, `@`) after whitespace are rejected. Extra input columns are ignored.

The parser treats IDs as text, keeps duplicates and preserves order. Import the ID column as text in a spreadsheet to keep leading zeros visible. A malformed record stops the file so the output cannot silently omit rows.

| File | Columns |
| --- | --- |
| Full results | `id,categories,confidence,needs_review` |
| Labels only | `id,categories` |

The five output labels are `flat`, `houseorplot`, `landparcel`, `commercial unit` and `others`. Scores in JSON and CSV range from 0 to 1. The dashboard displays percentages.

## Use the API directly

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/health` | Check that the service started |
| GET | `/model` | Check the active mode, evaluation results and review threshold |
| POST | `/predict` | Send JSON with a single `property_address` |
| POST | `/predict/batch` | Upload a multipart field named `file`. Select `output=json`, `output=csv` or `output=labels` |

Try a single prediction in PowerShell while the app is running.

```powershell
$body = @{ property_address = "Flat 204, Cedar Heights, Lakeview Road" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body $body
```

The single response includes `categories`, `confidence`, `needs_review`, all five `probabilities` and up to three supporting words in `signals`. In the example, the model favors `flat` and highlights “heights” and “flat”.

For batch predictions, use `curl.exe` on Windows or `curl` on Linux and macOS.

```bash
curl -f -F "file=@examples/addresses.csv" "http://127.0.0.1:8000/predict/batch?output=csv" -o predictions.csv
```

The default JSON response contains `total`, `review_count` and `rows`. The API returns HTTP 422 for invalid records and 413 if the uploaded file exceeds the byte limit.

## Model and results

The API builds a small logistic regression model once at startup. It normalizes Unicode, removes zero-width characters, folds selected lookalikes and replaces number sequences with a common marker. Word TF-IDF features capture phrases such as “business park”. Character sequences of three to five characters provide evidence when spelling or spacing changes.

The [generator](addresslab/synthetic.py) uses a fixed seed. Each category has 500 training rows and 100 test rows. The two splits use different templates and location names. The vocabulary is fitted only on training text.

| Synthetic evaluation | Result |
| --- | ---: |
| Correct predictions | 420 of 500 |
| Accuracy | 84.0% |
| Macro F1 | 0.838 |
| Predictions flagged for review | 171 of 500 |
| Errors among the flagged rows | 59 of 80 total errors |

These figures measure performance on fictional examples. Real addresses can have different class frequencies, abbreviations, scripts and naming conventions.

**Why show a review flag?** The largest class probability is the confidence score. The demo flags scores below 65%. This threshold missed 21 errors and also flagged 112 correct predictions. Before using it to make decisions, measure calibration and the cost of mistakes on representative labeled data.

**What do the supporting words mean?** For the demo model, each word's TF-IDF value is multiplied by the difference between its weights for the first and second classes. The dashboard shows up to three positive contributors. Character features and phrases also affect the prediction.

## Development

The Streamlit client calls the FastAPI service for predictions and metrics. The API processes uploads in chunks of 256 rows. Both interfaces use the same CSV writer, so their output columns agree.

To run the checks and reproduce the synthetic report, use the project environment's Python. On Windows, replace `python` below with `.\.venv\Scripts\python.exe` if your environment is inactive.

```bash
python -m unittest discover -s tests -v
python -m addresslab.model
```

| Code | Responsibility |
| --- | --- |
| [dashboard.py](dashboard.py) | Streamlit screens, review filter and downloads |
| [api.py](addresslab/api.py) | HTTP routes and service startup |
| [batch.py](addresslab/batch.py) | CSV validation and output formatting |
| [model.py](addresslab/model.py) | Text features, classifier and evaluation |
| [saved.py](addresslab/saved.py) | Optional local pipeline adapter |
| [tests](tests/) | API, data split and saved model checks |

The [GitHub Actions workflow](.github/workflows/checks.yml) runs the tests on Linux and Windows and checks both containers with the fictional demo.

## Troubleshooting

- **The `py` command fails.** Check `py -3.12 --version`. If `python --version` reports Python 3.12, use `python -m venv .venv` in the manual instructions.
- **A port is in use.** Stop the previous launcher or Compose stack before starting another copy. The dashboard uses port 8501 and the API uses 8000.
- **The dashboard says offline.** Check [API health](http://127.0.0.1:8000/health) and the first error in the terminal, then use **Reconnect**.
- **A CSV fails to load.** Export as UTF-8 CSV and use the [sample](examples/addresses.csv) as a template.

The default services listen on the local machine. The example has no sign-in or public deployment controls. Use fictional addresses for demonstrations and keep private datasets, trained models and prediction exports outside the repository.
