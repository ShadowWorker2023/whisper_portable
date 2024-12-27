from pathlib import Path
import shutil
import subprocess
import ffmpeg
from scipy.io import wavfile
import numpy as np
import noisereduce

RATE = 16000


def convert_mp3_to_wav(fname: str):
    # Конвертируем .mp3 в .wav
    ffmpeg.input(Path(f'..\\IN\\{fname}.mp3')).output(f'..\\tmp\\{fname}.wav', acodec='pcm_s16le', ar=RATE).run()


def noise_reducing(fname: str) -> str:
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
    return f'{fname}_reduced_noise'


def main():
    for fpath in Path('..\\IN').glob('*.*'):
        print(f'Обработка файла {fpath} начинается.')
        fname, fextension = str(fpath).split('\\')[-1].split('.')[-2], str(fpath).split('\\')[-1].split('.')[-1]
        # приводим файл к расширению .wav, копируем в папку \\tmp
        if fextension == 'mp3':
            convert_mp3_to_wav(fname)
        elif fextension == 'wav':
            try:
                shutil.copy(fpath, Path(f'..\\tmp\\{fname}.{fextension}'))
            except:
                fname = fname + '_'
                shutil.copy(fpath, Path(f'..\\tmp\\{fname}.{fextension}'))
        else:
            print(f'Файл {fpath} неизвестного типа {fextension}, должен быть .mp3 или .wav')
        # Уменьшаем уровень шума
        try:
            actual_fname = noise_reducing(fname)
        except:
            actual_fname = fname
        # Транскрибируем
        try:
            command = f"..\\whisper.cpp_relesed\\main.exe -m D:\\models\\whisper\\ggml-medium.bin -f ..\\tmp\\{actual_fname}.wav -l ru -otxt -t 4 -of ..\\OUT\\{fname}"
            subprocess.call(command, shell=True)  # shell=True
        except Exception as ex:
            print(str(ex))
        finally:
            # удаляем временные файлы
            Path(f'..\\tmp\\{fname}_reduced_noise.wav').unlink()
            Path(f'..\\tmp\\{fname}.wav').unlink()


if __name__ == "__main__":
    main()
