import os
import librosa
import soundfile as sf
import numpy as np

def preprocess_audio(input_path, output_path):
    os.makedirs(output_path, exist_ok=True)

    for file in os.listdir(input_path):
        if file.lower().endswith((".wav", ".mp3", ".ogg", ".flac", ".m4a")):
            file_path = os.path.join(input_path, file)

            try:
                audio, sr = librosa.load(file_path, sr=22050)

                #Fix duration (5 seconds BEST for your project)
                target_length = 5 * sr

                if len(audio) > target_length:
                    #take middle part (better than cutting start)
                    start = (len(audio) - target_length) // 2
                    audio = audio[start:start + target_length]
                else:
                    padding = target_length - len(audio)
                    audio = np.pad(audio, (0, padding))

                #Noise reduction (simple)
                audio = librosa.effects.preemphasis(audio)

                #Save as WAV
                filename = os.path.splitext(file)[0]
                output_file = os.path.join(output_path, filename + ".wav")

                sf.write(output_file, audio, sr)

                print("Processed:", file)

            except Exception as e:
                print("Skipped:", file, "| Error:", e)


if __name__ == "__main__":
    input_path = r"C:\Users\Helly\OneDrive\Desktop\unlabelled_proper"
    output_path = r"C:\Users\Helly\OneDrive\Desktop\clean_audio"

    preprocess_audio(input_path, output_path)