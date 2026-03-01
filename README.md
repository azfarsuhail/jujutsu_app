# 🤞 Jujutsu Kaisen: Domain Expansion Computer Vision App

An interactive Computer Vision application that tracks your hand signs in real-time and dynamically replaces your background with looping Jujutsu Kaisen "Domain Expansions" (or any video you choose) when specific poses are detected. 

Built as a fun "Reverse Cursed Technique" to heal from academic burnout, this project uses a custom-trained Machine Learning model to recognize complex, two-handed gestures.



## ✨ Features
* **Real-Time Hand Tracking:** Utilizes Google's MediaPipe to track 42 3D hand landmarks across both hands simultaneously.
* **Custom ML Gesture Classifier:** Powered by a Random Forest Classifier trained on a custom dataset of Jujutsu Kaisen hand signs (e.g., *Infinite Void*, *Malevolent Shrine*).
* **Dynamic Background Segmentation:** Strips away your real-world background and replaces it with seamless looping `.mp4` videos using MediaPipe Selfie Segmentation.
* **Auto-Recording Tool:** Includes a built-in script to easily capture and build your own custom gesture datasets.

## 🛠️ Tech Stack
* **Python 3.x**
* **OpenCV:** Real-time webcam capture and image processing.
* **MediaPipe (v0.10.14):** Hand landmark extraction and background segmentation.
* **Scikit-Learn:** Training the Random Forest Classifier.
* **Pandas & NumPy:** Data manipulation and matrix operations.

## 🚀 Installation & Setup

**1. Clone the repository**
```bash
git clone [https://github.com/azfarsuhail/jujutsu_app.git](https://github.com/azfarsuhail/jujutsu_app.git)
cd jujutsu_app

```

**2. Create a virtual environment (Recommended)**

```bash
python -m venv jjk_env
# Windows:
jjk_env\Scripts\activate
# Mac/Linux:
source jjk_env/bin/activate

```

**3. Install dependencies**
*Note: This project specifically uses MediaPipe v0.10.14 to utilize the legacy `solutions` API.*

```bash
pip install -r requirements.txt

```

## 🎮 How to Use

The project is split into three main phases: Data Collection, Model Training, and Execution.

### Phase 1: Build Your Dataset (`collect_data.py`)

If you want to train your own signs, you need to collect data first.

1. Open `collect_data.py` and change the `SIGN_NAME` variable at the top to the pose you are about to record (e.g., `"infinite_void"`, `"neutral"`).
2. Run the script: `python collect_data.py`
3. Press **`r`** to start auto-recording. Hold your hand sign and move slightly to capture varied angles. Press **`r`** again to stop.
4. Repeat for all the signs you want, making sure to include a `"neutral"` class (doing nothing). Data is saved to `jjk_hand_signs.csv`.

### Phase 2: Train the Model (`train_model.py`)

1. Once your CSV is populated, run the training script:

```bash
python train_model.py

```

2. The script will train a Random Forest Classifier, output the accuracy (aim for 85%+), and save the trained model as `jjk_model.pkl`.
*(Note: I originally trained my final model using a Tesla GPU on Google Colab, but this local script trains in seconds on most standard CPUs!)*

### Phase 3: Domain Expansion (`run_domain.py`)

1. Download a few looping `.mp4` background videos (e.g., space, fire, abstract designs).
2. Place the videos in your root folder.
3. Open `run_domain.py` and update the `video_paths` dictionary with your exact video file names:

```python
video_paths = {
    'infinite_void': 'space_loop.mp4',
    'malevolent_shrine': 'fire_loop.mp4',
    'neutral': None 
}

```

4. Run the app:

```bash
python run_domain.py

```

5. Throw a hand sign and watch your domain expand!

## 📂 Project Structure

```text
├── collect_data.py       # Script to auto-record 3D hand coordinates to CSV
├── train_model.py        # Script to train the Scikit-Learn model
├── run_domain.py         # Main script: Webcam, ML prediction, and video bg
├── jjk_hand_signs.csv    # Custom dataset (126-dimensional feature vectors)
├── jjk_model.pkl         # Compiled Machine Learning model
├── .gitignore            
└── README.md             

```

## 🤝 Contributing

Want to add more complex cursed techniques? Feel free to fork the repo, create a new branch, and submit a Pull Request!

*(Also, if anyone has high-quality seamless video loops for Mahoraga's wheel or Hakari's Restless Gambler domain, please let me know!)*

## 📝 License

This project is open-source and available under the MIT License.

