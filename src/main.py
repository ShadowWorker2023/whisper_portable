from pathlib import Path
import subprocess
from datetime import datetime
import logging
import ffmpeg
from scipy.io import wavfile
import numpy as np
import noisereduce

RATE = 16000
PATH_TO_MODELS = Path(r'D:\models\whisper')
MODEL_NAME = Path('ggml-medium.bin')


def convert_to_wav(fname: str, fext: str, work_dir: Path):
    # Конвертируем .mp3 а также другие типы файлов в .wav
    ffmpeg.input(str(work_dir / 'IN' / Path(f'{fname}.{fext}'))).output(str(work_dir / 'tmp' / Path(f'{fname}.wav')),
                                                                         acodec='pcm_s16le', ar=RATE).run()


def noise_reducing(fname: str, work_dir: Path) -> str:
    # Читаем файл
    rate, audio_data = wavfile.read(str(work_dir / 'tmp' / Path(f'{fname}.wav')))
    # уменьшаем уровень шума
    orig_shape = audio_data.shape
    data = np.reshape(audio_data, (2, -1))
    reduced_noise = noisereduce.reduce_noise(
        y=data,
        sr=rate,
        stationary=True
    )
    # записываем
    wavfile.write(str(work_dir / 'tmp' / Path(f'{fname}_reduced_noise.wav')), rate, reduced_noise.reshape(orig_shape))
    return f'{fname}_reduced_noise'


def main(work_dir: Path):
    pathes = Path(work_dir / 'IN').glob('*.*')
    if pathes:
        for fpath in pathes:
            if fpath.is_file():
                start_time = datetime.now()  # засечем время
                logging.info(f'Обработка файла {fpath} начинается.')
                fname, fext = fpath.name.split('.')[0], fpath.name.split('.')[1]
                # приводим файл к расширению .wav, копируем в папку \\tmp
                try:
                    convert_to_wav(work_dir=work_dir, fname=fname, fext=fext)
                except Exception as ex:
                    logging.exception(str(ex))
                    exit()
                # Уменьшаем уровень шума
                try:
                    actual_fname = noise_reducing(fname=fname, work_dir=work_dir)
                except:
                    actual_fname = fname
                    logging.warning('Не удалось уменьшить уровень шума, работаем с оригинальным файлом.')
                # Транскрибируем
                try:
                    whisper_path = str(work_dir / 'whisper.cpp_relesed' / 'main.exe')
                    model = str(PATH_TO_MODELS / MODEL_NAME)
                    command = f"{whisper_path} -m {model} -f {work_dir / 'tmp' / actual_fname}.wav -l ru -otxt -t 4 -of {work_dir / 'OUT' /fname}"
                    subprocess.call(command, shell=True)  # shell=True
                    # посчитаем время обработки файла
                    end_time = datetime.now()
                    td = (end_time - start_time).total_seconds()
                    logging.info(f"Обработка файла {fpath} моделью {model} заняла : {td:.01f} секунд")
                except Exception as ex:
                    logging.exception(str(ex))
                finally:
                    # удаляем временные файлы
                    try:
                        Path(work_dir / 'tmp' / f'{fname}_reduced_noise.wav').unlink()
                    except:
                        pass
                    try:
                        Path(work_dir / 'tmp' / f'{fname}.wav').unlink()
                    except:
                        pass
                # перемещаем обработанный файл
                try:
                    fpath.rename(work_dir / 'IN' / 'processed' / fpath.name)
                except Exception as ex:
                    logging.exception(f'Ошибка перемещения обработанного файла {fpath}:{ex}')
    else:
        logging.warning(f'Нет файлов в целевой дирректории.')


def add_logging(work_dir: Path):
    logging.basicConfig(level=logging.INFO,
                        handlers=[logging.FileHandler(
                                 work_dir / 'logs' / f'transcription_{str(datetime.today().strftime("%d.%m.%Y"))}.log',
                                 'a', 'utf-8')],
                        format='%(asctime)s-%(levelname)s-%(message)s')


def create_dirs_structure(work_dir: Path):
    dirs = (work_dir / 'IN',
            work_dir / 'OUT',
            work_dir / 'tmp',
            work_dir / 'logs',
            work_dir / 'IN' / 'processed')
    for dir in dirs:
        if not dir.exists():
            dir.mkdir(parents=True)


if __name__ == "__main__":
    work_dir = Path.cwd()  # Path.cwd() - prod, Path.cwd().parent - pycharm
    create_dirs_structure(work_dir=work_dir)
    add_logging(work_dir=work_dir)
    main(work_dir=work_dir)
