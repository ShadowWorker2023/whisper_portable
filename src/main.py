from pathlib import Path
import subprocess
from datetime import datetime
import logging
import ffmpeg
from scipy.io import wavfile
import numpy as np
import noisereduce

RATE = 16000


def convert_to_wav(fname: str, fextention: str):
    # Конвертируем .mp3 а также другие типы файлов в .wav
    ffmpeg.input(Path(f'..\\IN\\{fname}.{fextention}')).output(f'..\\tmp\\{fname}.wav', acodec='pcm_s16le', ar=RATE).run()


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
        start = datetime.now()  # засечем время
        logging.info(f'Обработка файла {fpath} начинается.')
        fname, fextension = str(fpath).split('\\')[-1].split('.')[-2], str(fpath).split('\\')[-1].split('.')[-1]
        # приводим файл к расширению .wav, копируем в папку \\tmp
        try:
            convert_to_wav(fname, fextension)
        except Exception as ex:
            logging.exception(str(ex))
            exit()
        # Уменьшаем уровень шума
        try:
            actual_fname = noise_reducing(fname)
        except:
            actual_fname = fname
            logging.info('Не удалось уменьшить уровень шума, работаем с оригинальным файлом.')
        # Транскрибируем
        try:
            whisper_path = '..\\whisper.cpp_relesed\\main.exe'
            model = 'D:\\models\\whisper\\ggml-medium.bin'
            command = f"{whisper_path} -m {model} -f ..\\tmp\\{actual_fname}.wav -l ru -otxt -t 4 -of ..\\OUT\\{fname}"
            subprocess.call(command, shell=True)  # shell=True
        except Exception as ex:
            logging.exception(str(ex))
        finally:
            # удаляем временные файлы
            Path(f'..\\tmp\\{fname}_reduced_noise.wav').unlink()
            Path(f'..\\tmp\\{fname}.wav').unlink()
        # посчитаем время обработки файла
        end = datetime.now()
        td = (end - start).total_seconds()
        logging.info(f" Обработка файла {fpath} моделью {model} заняла : {td:.01f} секунд")
        # перемещаем обработанный файл
        fpath.rename(f'..\\IN\\processed\\{str(fpath.name)}')


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        handlers=[logging.FileHandler(f'..\\logs\\transcription_{str(datetime.today().strftime("%d.%m.%Y"))}.log', 'a', 'utf-8')],
                        format='%(asctime)s-%(levelname)s-%(message)s')
    main()
