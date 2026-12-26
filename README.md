# Tunisian Hate Speech Detection

A web app that classifies Tunisian comments, written in **Arabic letters** or in **Latin letters** (Arabizi, such as "barnemej behi barcha"). It works in Arabic, French and English.

**[Try the live demo](https://tunisian-hate-speech.streamlit.app/)** (light version). If the demo is asleep, click the button to wake it up and wait a little.

![The app, with the list of models](docs/app.jpg)

> The screenshots and examples contain insults, because that is what the models detect.

## What it does

- Classifies one comment or a list of up to 200, with a confidence score.
- Detects the alphabet of each comment and sends it to the right model.
- Compares up to six models side by side.
- Warns when a model never learned the alphabet of a comment.

![Three models answering the same comment](docs/compare.jpg)

## Models

| Comments | Model | Answers | Macro F1 on the test |
|---|---|---|---|
| Arabic letters | SVM + AraBERT + TunBERT, averaged | Normal, Abusive, Hate | 0.756 |
| Latin letters | SVM + DziriBERT, averaged | Normal, Offensive | 0.892 on the whole test, 0.767 on random comments |

The two rows use different data and labels, so they cannot be compared with each other.

For Arabic letters, accuracy is 0.806 and F1 on the *Hate* class is 0.677.

The **light version** uses only the two SVMs, without the large model files. Its macro F1 is 0.714 for Arabic letters, and 0.881 (whole test) or 0.719 (random comments) for Latin letters.

## Main steps

1. **First version:** ten classic and deep learning models trained on about 173,000 comments. A linear SVM was the best (macro F1 0.835).
2. **Problem found:** in that data, most "Hate" labels on Latin-letter comments really meant *negative opinion*. The high score did not measure hate speech.
3. **Arabic letters:** new models trained on T-HSAB, a published Tunisian hate speech dataset. Pretrained Arabic models were compared with cross-validation, and the test set was kept for the end.
4. **Latin letters:** no public Tunisian dataset with hate labels was found, so 1,800 TUNIZI comments received new labels.

On the Latin-letter test, the new model and the first version compare as follows:

| Test | First version | New model | Gain (95% interval) |
|---|---|---|---|
| All 297 comments | 0.738 | 0.892 | +0.154 (0.097 to 0.212) |
| 150 random comments | 0.540 | 0.767 | +0.227 (0.135 to 0.322) |

## Limits

- **The labels of the Latin-letter comments, including the test, were chosen by an AI assistant (Claude).** No Tunisian speaker has checked them. The scores show how well the model agrees with that assistant, which favours the new model over the first version.
- On random Latin-letter comments, the model misses about 3 offensive comments in 10, and nearly half of the comments it flags are normal.
- Some published T-HSAB labels are debatable.
- The app is a study project. It should not be used alone to moderate or judge people.

## Project files

| Folder | Content |
|---|---|
| `Web` | The Streamlit app and the models |
| `Kaggle` | Notebooks that trained the final models (GPU) |
| `Test` | Notebook of the first version, with its results |
| `docs` | Screenshots |

To install and use the app, see [GUIDE.md](GUIDE.md).

## Built with

Python, Streamlit, scikit-learn, PyTorch, Hugging Face Transformers, TensorFlow (first version) and Kaggle GPUs. An AI assistant (Claude) helped with the code, the training notebooks and the labels described above.

## Sources

- [T-HSAB](https://github.com/Hala-Mulki/T-HSAB-A-Tunisian-Hate-Speech-and-Abusive-Dataset), Haddad, Mulki and Oueslati, 2019
- [TUNIZI](https://github.com/iCompass-ai/TUNIZI), Fourati et al.
- [Offensive Language Detection in Arabizi](https://aclanthology.org/2023.arabicnlp-1.36), Bensalem et al., 2023 (tested as extra training data, not used in the final model)
- Pretrained models: [AraBERT Twitter](https://huggingface.co/aubmindlab/bert-base-arabertv02-twitter), [TunBERT](https://huggingface.co/tunis-ai/TunBERT), [DziriBERT](https://huggingface.co/alger-ia/dziribert)

The raw comments are not included, because they were written by real people.
