# Human Emotion Recognition System Using Gaussian Mixture Models

A speech emotion recognition system that classifies the emotion in a spoken audio clip using **MFCC features** and **Gaussian Mixture Models (GMMs)**. One GMM is trained per emotion on the [RAVDESS](https://zenodo.org/record/1188976) emotional speech dataset, and a new clip is assigned the emotion whose model gives it the highest likelihood.

## Emotions recognised

| Code | Emotion | Code | Emotion |
|------|---------|------|---------|
| 01 | Neutral | 05 | Angry |
| 02 | Calm | 06 | Fearful |
| 03 | Happy | 07 | Disgust |
| 04 | Sad | 08 | Surprised |

## How it works

1. **Feature extraction**: each `.wav` file is loaded with `librosa` at its native sample rate, and 13 MFCCs are computed. They are averaged over time, so each clip becomes one 13-dimensional feature vector.
2. **Labelling**: the emotion is read from the RAVDESS file name (the third hyphen-separated field, e.g. `03-01-`**`05`**`-01-02-01-12.wav` → Angry).
3. **Train/test split**: 80% training, 20% testing (`random_state=42`).
4. **Training**: for each emotion, a `GaussianMixture` with 4 components and diagonal covariance (`max_iter=200`) is fitted on that emotion's training vectors.
5. **Classification**: a clip is scored against all eight GMMs, and the emotion with the highest log-likelihood wins.
6. **Evaluation and saving**: accuracy on the test set is printed, and the trained models are saved to `gmm_models.pkl` with `pickle`.
7. **Prediction**: a Tkinter file dialog lets you pick any `.wav` file and prints the predicted emotion.

```
.wav file ─► MFCC (13) ─► mean over time ─► score with 8 GMMs ─► highest log-likelihood ─► emotion
```

## Tech stack

- Python 3
- [librosa](https://librosa.org/): audio loading and MFCC extraction
- [scikit-learn](https://scikit-learn.org/): `GaussianMixture`, train/test split, accuracy
- NumPy
- Tkinter: file picker for prediction
- pickle: model persistence

## Getting started

### 1. Clone the repository

```bash
git clone https://github.com/Keshav1908-ai/Human-Emotion-Recognition-System-Using-Gaussian-Mixture-Model.git
cd Human-Emotion-Recognition-System-Using-Gaussian-Mixture-Model
```

### 2. Install dependencies

```bash
pip install librosa numpy scikit-learn
```

Tkinter comes with most Python installations. On Debian/Ubuntu you may need `sudo apt install python3-tk`.

### 3. Download the dataset

Download the **RAVDESS Emotional Speech Audio** dataset (`Audio_Speech_Actors_01-24.zip`) and extract it. The script expects one folder per actor:

```
RAVDESS_Emotional_Speech/
├── Actor_01/
│   ├── 03-01-01-01-01-01-01.wav
│   └── ...
├── Actor_02/
└── ...
```

### 4. Set the paths

Open `human_emotion_recognition.py` and update these two variables for your machine:

```python
dataset_path = "path/to/RAVDESS_Emotional_Speech"
model_path   = "path/to/gmm_models.pkl"
```

### 5. Run

```bash
python human_emotion_recognition.py
```

The script will:

1. extract features from every clip in the dataset,
2. train the eight emotion GMMs,
3. print the test accuracy,
4. save the models to `model_path`,
5. open a file dialog so you can pick a `.wav` file and see its predicted emotion.

## Project structure

```
.
├── human_emotion_recognition.py   # feature extraction, training, evaluation, prediction
└── README.md
```

## Possible improvements

- Add delta and delta-delta MFCCs, chroma, or spectral features instead of only mean MFCCs
- Tune the number of GMM components and covariance type per emotion
- Report per-class precision, recall and a confusion matrix
- Split training and prediction into separate scripts so prediction can reuse the saved model without retraining
- Compare against SVM, Random Forest or CNN/LSTM baselines

## Acknowledgements

Livingstone SR, Russo FA (2018). *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)*. PLoS ONE 13(5): e0196391. https://doi.org/10.1371/journal.pone.0196391

## Author

**Keshav Tripathi**, [GitHub](https://github.com/Keshav1908-ai)
