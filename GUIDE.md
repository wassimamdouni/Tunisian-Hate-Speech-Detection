# Guide

How to install, use and change the app. For a presentation of the project, see [README.md](README.md).

## 1. Install

You need Python 3.12 or later (tested with 3.14), about 2 GB of free memory, and the commands below, for Windows. Run them from the `Web` folder:

    py -m venv .venv
    .venv\Scripts\pip install -r requirements.txt -r requirements-bert.txt

On Linux or macOS, use `python3 -m venv .venv` and replace `.venv\Scripts\` with `.venv/bin/`.

## 2. Add the large model files

Three files are too large for GitHub:

    Web/models/combined/AraBERT/model.safetensors          270 MB
    Web/models/combined/TunBERT/model.safetensors          219 MB
    Web/models/combined/latin/DziriBERT/model.safetensors  249 MB

Copy them to these exact places. **Without them, the app runs as a light version**: only the SVM models and the old model, in very little memory. It then needs only `requirements.txt`.

You can also train the models again with the notebooks (section 5).

## 3. Start

From the `Web` folder:

    .venv\Scripts\streamlit run webcode.py

The page opens at http://localhost:8501. The first analysis can take a minute, while the models load.

## 4. Use

1. Choose the language and the light or dark mode at the top.
2. Choose **One comment** or **Several comments** (one per line, 200 at most).
3. Choose the models. *Combined* is the best one and is already selected.
4. Write the comment and press **Analyze**.

| Model | Learned from | Answers |
|---|---|---|
| Combined | Arabic and Latin letters | Normal, Abusive, Hate; or Normal, Offensive for Latin letters |
| SVM | Arabic and Latin letters | Same as Combined |
| AraBERT, TunBERT | Arabic letters | Normal, Abusive, Hate |
| DziriBERT | Latin letters | Normal, Offensive |
| Light model | Arabic and Latin letters | Same as Combined, with the SVMs only (when the large files are missing) |
| Old model | Both | Hate, Not hate |

- **Abusive:** insults or swearing. **Hate:** an attack on a group. **Offensive:** either of the two.
- An orange note appears when a model never learned the alphabet of the comment. Do not trust that answer.

## 5. Train again

**Final models:** upload a notebook from `Kaggle` to [Kaggle](https://www.kaggle.com), turn on the GPU and the internet, and run it. They download their data themselves.

| Notebook | Role |
|---|---|
| `tunisian-hate-speech-marbert` | First comparison: SVM and MARBERT |
| `tunisian-hate-speech-model-comparison` | Comparison of pretrained Arabic models and their combinations |
| `tunisian-hate-speech-corrected-labels` | Test of corrected labels (no gain); trains the Arabic-letter models of the app |
| `tunisian-arabizi-offensive-speech` | Latin-letter model of the app |

**First version:** `Test/ProjetNLP-3.ipynb` needs the files `Data.csv`, `Data1.xlsx`, `Data2.xlsx`, `Data4.csv` and `Data5.csv` in `Test/dataset`. They are not published, because they contain comments by real people. The saved results are visible in the notebook.

## 6. Change the app

All files are in `Web`.

| To change | Edit |
|---|---|
| Texts and translations | `translations.py` |
| Colours and font | `.streamlit/config.toml` |
| Picture at the top | Add `banner.jpg` or `banner.png` (about 1600 x 400) in `assets` |
| Model selected first | `DEFAULT_MODEL` in `webcode.py` |
| Hide the model list | `FINAL_MODEL = "combined"` in `webcode.py` |
| Page and model code | `webcode.py`, `model_store.py` |

Do not change `text_cleaning.py` without training again: the models need the same cleaning as in training.

**Add a model:** put a Hugging Face folder or a `.joblib` file in `Web/models`. A folder with a `combined.json` file averages several models, like `models/combined`.

## 7. Problems

| Problem | Solution |
|---|---|
| *Light model* is in the list instead of *Combined* | The large files are missing: see section 2 |
| "This model needs more libraries" | Install `requirements-bert.txt` |
| Port 8501 is already used | Add `--server.port 8502` to the start command |
| An old version of the page stays | Stop the app with Ctrl+C and start it again |

A `.joblib` file can run code when it is opened. Only add files you trust.
