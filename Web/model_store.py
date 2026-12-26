"""Find, load and run the trained models, whatever their type.

Three kinds are supported:
- a `.joblib` file exported by Test/ProjetNLP-3.ipynb (scikit-learn);
- a folder saved by a Kaggle notebook (Hugging Face format);
- a folder with a `combined.json` file, which averages several of the above.

A `.joblib` file can run code when it is opened: only add files you trust.
"""
import json
import unicodedata
from pathlib import Path

from text_cleaning import clean_text

APP_DIR = Path(__file__).parent
MODELS_DIR = APP_DIR / "models"
COMBINED = "combined.json"
LIGHT = "light"  # name of the combined model when its large files are missing: only its SVMs run
MAX_LENGTH = 96  # same as in the Kaggle notebooks


def is_complete(path):
    """True for a combined model with all its files. The large ones are not on GitHub."""
    if not (path / COMBINED).is_file():
        return False
    settings = json.loads((path / COMBINED).read_text(encoding="utf-8"))
    latin = path / settings["latin_model"] if "latin_model" in settings else None
    return (all((path / name / "model.safetensors").is_file() for name in settings["transformers"])
            and (latin is None or latin.is_file() or is_complete(latin)))


def find_models():
    """Return {name: path}. The notebook exports its model next to the app."""
    paths = [APP_DIR / "hate_speech_model.joblib"]
    if MODELS_DIR.is_dir():
        paths += sorted(MODELS_DIR.iterdir())
    models = {
        path.stem if path.is_file() else path.name: path
        for path in paths
        if (path.is_file() and path.suffix == ".joblib") or (path / "config.json").is_file() or is_complete(path)
    }
    light = next((path for path in paths if (path / COMBINED).is_file() and not is_complete(path)), None)
    return {**models, LIGHT: light} if light else models


def part_names(path):
    """Names of the models inside a combined model, which can also run alone."""
    if not is_complete(path):
        return []
    settings = json.loads((path / COMBINED).read_text(encoding="utf-8"))
    latin = path / settings.get("latin_model", "")
    names = ["SVM", *settings["transformers"]]
    return names + [n for n in part_names(latin) if n not in names] if latin != path else names


def version_of(path):
    """Changes when the model files are replaced, so that the app reloads them."""
    files = [path] if path.is_file() else [f for f in path.rglob("*") if f.is_file()]
    return max(f.stat().st_mtime_ns for f in files)


def is_latin(text):
    """True if a comment has more Latin than Arabic letters (Arabizi, French...)."""
    letters = [unicodedata.name(c, "") for c in clean_text(text) if c.isalpha()]
    return sum(n.startswith("LATIN") for n in letters) > sum(n.startswith("ARABIC") for n in letters)


def load_model(path):
    if path.is_file():
        return SklearnModel(path)
    return CombinedModel(path) if (path / COMBINED).is_file() else TransformerModel(path)


class SklearnModel:
    def __init__(self, path):
        import joblib

        saved = joblib.load(path)
        self.pipeline = saved["pipeline"]
        self.label_names = saved["label_names"]
        self.description = saved.get("model_name", "scikit-learn")
        self.test_scores = saved.get("test_scores", {})

    @property
    def labels(self):
        return [self.label_names[c] for c in self.pipeline.classes_]

    def predict(self, texts):
        """Return one (label, confidence) per text. Confidence is None if unavailable."""
        # The pipeline cleans the text itself, exactly as during training.
        names = [self.label_names[int(p)] for p in self.pipeline.predict(texts)]
        if hasattr(self.pipeline, "predict_proba"):
            confidences = self.pipeline.predict_proba(texts).max(axis=1).tolist()
        else:  # LinearSVC has no probabilities
            confidences = [None] * len(texts)
        return list(zip(names, confidences))


class TransformerModel:
    test_scores = {}

    def __init__(self, path):
        # Imported here: the app must still run without these large libraries.
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as error:
            raise RuntimeError("This model needs more libraries: pip install -r requirements-bert.txt") from error

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
        self.model.float().to(self.device).eval()
        config = self.model.config
        self.labels = [config.id2label[i] for i in range(config.num_labels)]
        self.description = config.model_type.upper()

    def probabilities(self, cleaned):
        """Return one row per cleaned text, with one probability per label."""
        rows = []
        with self.torch.inference_mode():
            for i in range(0, len(cleaned), 32):
                batch = self.tokenizer(cleaned[i:i + 32], truncation=True, max_length=MAX_LENGTH,
                                       padding=True, return_tensors="pt").to(self.device)
                rows += self.model(**batch).logits.softmax(-1).tolist()
        return rows

    def predict(self, texts):
        cleaned = [clean_text(text) for text in texts]  # as in the notebooks
        return most_likely(self.labels, self.probabilities(cleaned))


class CombinedModel:
    """Averages the probabilities of an SVM and several Hugging Face models.

    They were trained on Arabic letters only, so comments in Latin letters go to
    another model (`latin_model`), which answers only "normal" or "offensive".
    """

    def __init__(self, path):
        import joblib

        settings = json.loads((path / COMBINED).read_text(encoding="utf-8"))
        self.labels = settings["labels"]
        self.description = settings["description"]
        self.test_scores = settings.get("test_scores", {})
        self.svm = joblib.load(path / settings["svm"])
        self.latin_model = load_model(path / settings["latin_model"]) if "latin_model" in settings else None
        self.names = settings["transformers"]
        if not is_complete(path):  # light version
            self.names, self.description = [], "SVM"
            self.test_scores = settings.get("svm_scores", {})
        self.transformers = [TransformerModel(path / name) for name in self.names]
        if self.svm.classes_.tolist() != list(range(len(self.labels))) or any(m.labels != self.labels for m in self.transformers):
            raise ValueError("the combined models do not have the same labels")

    def svm_probabilities(self, cleaned):
        import numpy as np

        scores = self.svm.decision_function(cleaned)
        if scores.ndim == 1:  # with two labels, the SVM gives a single score
            scores = np.column_stack([-scores, scores])
        scores = np.exp(scores - scores.max(axis=1, keepdims=True))  # softmax, as in the notebook
        return scores / scores.sum(axis=1, keepdims=True)

    def probabilities(self, cleaned):
        import numpy as np

        parts = [self.svm_probabilities(cleaned)]
        parts += [model.probabilities(cleaned) for model in self.transformers]
        return np.mean(parts, axis=0).tolist()

    def part(self, name):
        """One of the averaged models alone, without loading it a second time."""
        latin_parts = self.latin_model.own_parts() if isinstance(self.latin_model, CombinedModel) else {}
        return PartModel(name, self.own_parts().get(name), latin_parts.get(name))

    def own_parts(self):
        return {"SVM": (self.labels, self.svm_probabilities),
                **{name: (self.labels, model.probabilities) for name, model in zip(self.names, self.transformers)}}

    def predict(self, texts):
        latin = [self.latin_model is not None and is_latin(text) for text in texts]
        arabic_texts = [clean_text(text) for text, other in zip(texts, latin) if not other]
        latin_texts = [text for text, other in zip(texts, latin) if other]
        arabic_answers = iter(most_likely(self.labels, self.probabilities(arabic_texts)) if arabic_texts else [])
        latin_answers = iter(self.latin_model.predict(latin_texts) if latin_texts else [])
        answers = [next(latin_answers if other else arabic_answers) for other in latin]
        return [(label.lower(), confidence) for label, confidence in answers]


class PartModel:
    """One model of a combined model: an Arabic-letter version, a Latin-letter version, or both."""

    test_scores = {}

    def __init__(self, name, arabic, latin):
        self.description = name
        self.arabic, self.latin = arabic, latin
        self.labels = list(dict.fromkeys(label for version in (arabic, latin) if version for label in version[0]))

    def trained_on(self, text):
        """False if the model never learned the alphabet of this comment."""
        return (self.latin if is_latin(text) else self.arabic) is not None

    def predict(self, texts):
        answers = [None] * len(texts)
        latin = [is_latin(text) for text in texts]
        for alphabet, version in ((False, self.arabic or self.latin), (True, self.latin or self.arabic)):
            rows = [i for i, other in enumerate(latin) if other == alphabet]
            if rows:
                labels, probabilities = version
                found = most_likely(labels, probabilities([clean_text(texts[i]) for i in rows]))
                for i, answer in zip(rows, found):
                    answers[i] = answer
        return answers


def most_likely(labels, rows):
    """Return one (label, confidence) per row of probabilities."""
    best = [max(range(len(labels)), key=row.__getitem__) for row in rows]
    return [(labels[i], row[i]) for i, row in zip(best, rows)]
