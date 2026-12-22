"""Контрольный замер одного последовательного процесса на Windows."""
import argparse
import ctypes
import json
import os
import time
from ctypes import wintypes

from round1 import OUT, main


def sample():
    values = [wintypes.FILETIME() for _ in range(3)]
    if not ctypes.windll.kernel32.GetSystemTimes(*(ctypes.byref(t) for t in values)):
        raise ctypes.WinError()
    idle, kernel, user = [(t.dwHighDateTime << 32) + t.dwLowDateTime for t in values]
    return (time.perf_counter(), time.process_time(), (kernel + user - idle) / 1e7)


def load(start, end):
    seconds, own, total = [b-a for a,b in zip(start, end)]
    return dict(seconds=round(seconds,2), process_cores=round(own/seconds,3),
                total_cores=round(total/seconds,3), other_cores=round((total-own)/seconds,3))


def run(directory):
    previous = []
    for _ in range(12):
        start = sample()
        time.sleep(5)
        idle = load(start, sample())
        previous.append(idle)
        print("Фоновая нагрузка", idle, flush=True)
        if idle["other_cores"] < 1:
            break
    else:
        raise SystemExit("Высокая фоновая нагрузка. Запустите позже.")
    start = sample()
    main("cpu", directory)
    during = load(start, sample())
    print("Нагрузка при замере", during)
    data = {"logical_processors":os.cpu_count(), "before":previous, "during":during}
    (directory/"round1-cpu-load.json").write_text(json.dumps(data,indent=2),"utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default=".")
    run(OUT / parser.parse_args().folder)
