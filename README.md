PetSense - Animal Sound Classification
This project is a machine learning system that classifies animal sounds (cat and dog) and predicts their emotions using audio features.

Features
* Extracts features using MFCC, Chroma, and Mel Spectrogram
* Classifies animal (cat or dog)
* Predicts emotion from sound
* Displays confidence score
* Uses Random Forest algorithm

Dataset
Due to GitHub file size limitations, the original audio dataset is not uploaded.
Instead, a `dataset.txt` file has all the dataset links which are used in this project.
> To run this project, you need to download or create your own dataset of `.wav` audio files and organize it as shown below.

Dataset Structure
dataset/
│
├── cat/
│   ├── happy/
│   ├── angry/
│   └── ...
│
├── dog/
│   ├── bark/
│   ├── aggressive/
│   └── ...

Requirements
Install dependencies:
```
pip install -r requirements.txt
```

How to Run
1. Update dataset path in code:
```
data_path = "your_dataset_path"
```
2. Run the program:
```
python your_file_name.py
```

Output
* Animal
* Age (random prediction)
* Emotion
* Confidence score
* Model accuracy

Model
* Algorithm: Random Forest
* Train-test split: 80-20

File Generated
* `rf_model.pkl` → trained model

