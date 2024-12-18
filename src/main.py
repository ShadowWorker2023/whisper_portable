from pathlib import Path
import subprocess
import ffmpeg
from scipy.io import wavfile
import numpy as np
import noisereduce

RATE = 16000
fname = 'Example'
# Конвертируем .mp3 в .wav
ffmpeg.input(Path(f'..\\IN\\{fname}.mp3')).output(f'..\\tmp\\{fname}.wav', acodec='pcm_s16le', ar=RATE).run()
# Читаем файл
rate, audio_data = wavfile.read(f'..\\tmp\\{fname}.wav')
# уменьшаем уровень шума
orig_shape = audio_data.shape
data = np.reshape(audio_data, (2, -1))
reduced_noise = noisereduce.reduce_noise(
    y=data,
    sr=rate,
    stationary=True
)
# записываем
wavfile.write(f'..\\tmp\\{fname}_reduced_noise.wav', rate, reduced_noise.reshape(orig_shape))
# Транскрибируем
command = f"..\\whisper.cpp_relesed\\main.exe -m D:\\models\\whisper\\ggml-medium.bin -f ..\\tmp\\{fname}_reduced_noise.wav -l ru -otxt -t 4"
subprocess.call(command)  # shell=True
# переносим результат в папку OUT
Path(f'..\\tmp\\{fname}_reduced_noise.wav.txt').rename(Path(f'..\\OUT\\{fname}.txt'))
# удаляем временные файлы
Path(f'..\\tmp\\{fname}_reduced_noise.wav').unlink()
Path(f'..\\tmp\\{fname}.wav').unlink()
