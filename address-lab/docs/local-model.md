# Use an existing local classifier

The default launcher uses the fictional demo. A second mode can load a saved scikit-learn classifier from a separate folder on your computer. This option leaves the original project in place.

**Only point the launcher at a project you trust.** Joblib can execute Python code while loading a model. The API never accepts a model file or a project path in an HTTP request.

## Windows

1. Keep the two folders separate. Extract Address Lab into its own folder. Leave the existing project where it is.
2. Stop the demo with **Ctrl+C** if it is running.
3. Open the Address Lab folder in VS Code. Choose **Terminal → New Terminal**. Check that `Get-ChildItem .\start_windows.bat` finds the launcher.
4. Set the path to the folder containing `best_model`. For example, if your original folder is named **Property Classifier** under Downloads, use the following commands.

```powershell
$project = Join-Path $HOME "Downloads\Property Classifier"
Test-Path "$project\best_model\classifier.joblib"
```

If the check prints `True`, start the app.

```powershell
.\start_windows.bat --trusted-project "$project"
```

If it prints `False`, set `$project` to the full path of your existing folder and repeat the check.

Open [the dashboard](http://127.0.0.1:8501). The banner should read **LOCAL MODEL**. Select **Model report** to see the saved evaluation if present. The [model endpoint](http://127.0.0.1:8000/model) also identifies the active mode as `"data": "local"`.

To return to the shareable demo, stop the app with **Ctrl+C** and double-click **start_windows.bat** with no arguments.

If you prefer to use an environment you already created for Address Lab, run `.\.venv\Scripts\python.exe run.py --open --trusted-project "$project"`.

## macOS and Linux

From the Address Lab folder, after installing the [Python requirements](../README.md), run the following command with your own path.

```bash
.venv/bin/python run.py --open --trusted-project "$HOME/Downloads/Property Classifier"
```

## What the adapter reads

| File in your separate project | Purpose |
| --- | --- |
| `best_model/classifier.joblib` | Fitted pipeline with `classes_` and `predict_proba` that accepts a list of raw strings |
| `address.py` and `features.py` | Original preprocessing functions when the pipeline refers to these modules |
| `reports/confusion_matrix.csv` | Optional aggregate counts for the report when running with Python |

The pipeline must use the five labels in the [README](../README.md). The confusion matrix needs those labels in the same order in both the header and first column. The adapter computes accuracy and macro F1 from the counts. It does not retrain the model or read a training CSV. Make sure the report and model belong to the same project.

For each single prediction the adapter removes one word at a time, considering up to 20 words of at least three letters. It shows up to three words whose removal reduces the winner's lead over the runner-up by more than two percentage points. These are clues about the decision. Removing words can also change nearby character features. Batch requests skip this extra work.

## Optional Docker setup

This variant requires all four files in the table. The extra Compose file mounts just those files read-only into the API container. Docker Desktop needs access to the selected folder.

From PowerShell in Address Lab, with the default stack stopped, run the following commands.

```powershell
$env:ADDRESSLAB_PROJECT = (Resolve-Path "$HOME\Downloads\Property Classifier").Path
docker compose -f compose.yaml -f compose.local.yaml config --quiet
docker compose -f compose.yaml -f compose.local.yaml up --build
```

Press **Ctrl+C** to stop, then run the following commands in the same terminal.

```powershell
docker compose -f compose.yaml -f compose.local.yaml down
Remove-Item Env:ADDRESSLAB_PROJECT
```

## Keep private work separate

Use the default **SYNTHETIC DATA DEMO** for public screenshots. Keep the original project, model, reports, real inputs and exported predictions outside the public repository. The adapter deliberately uses the same validation rules as the demo. For instance, a blank address triggers a validation error before any prediction is attempted.
