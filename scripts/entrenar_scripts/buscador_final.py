"""
Experimento final (estructura de buscador_train_opt.py).
Para cada agente y cada semilla se hace un entrenamiento completo con train_test de
buscador_train.py: entrenamiento, test voraz, agentes de referencia, modelo (.pkl) y JSON.
Además se guardan una vez los datos del ordenador en results/hardware_final.json.
"""
from scripts.entrenar_scripts.buscador_train import read_config, model_filename, train_test
import numpy as np
import platform
import datetime
import ctypes
import time
import json
import os
import sys

HARDWARE_FILENAME = os.path.join('results', 'hardware_final.json')


def ram_gb():
    """
    RAM total en GB. Solo en Windows (con ctypes, sin paquetes nuevos); en otro sistema, None.
    """
    if platform.system() != 'Windows':
        return None

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                    ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                    ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                    ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
    memoria = MEMORYSTATUSEX()
    memoria.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memoria))
    return round(memoria.ullTotalPhys / 1024 ** 3, 1)


def nombre_cpu():
    """
    Nombre comercial de la CPU (registro de Windows); si no se puede, platform.processor().
    """
    try:
        import winreg
        clave = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0')
        return winreg.QueryValueEx(clave, 'ProcessorNameString')[0].strip()
    except (ImportError, OSError):
        return platform.processor()


def save_hardware():
    """
    Guarda los datos del ordenador en results/hardware_final.json (una sola vez).
    """
    hardware = {"time_string": datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
                "cpu": nombre_cpu(),
                "nucleos_logicos": os.cpu_count(),
                "ram_gb": ram_gb(),
                "sistema_operativo": platform.platform(),
                "python": platform.python_version()}
    os.makedirs('results', exist_ok=True)
    with open(HARDWARE_FILENAME, "w", encoding='utf-8') as f:
        json.dump(hardware, f, indent=2)
    return hardware


def config_ejecucion(config, agente, seed):
    """
    Configuración de una ejecución, con el mismo formato que los YAML de buscador_train.py.
    """
    return {"semilla": seed,
            "entorno": config['entorno'],
            "agente": agente,
            "params": config['agentes'][agente]['params'],
            "total_episodes_train": config['total_episodes_train'],
            "total_episodes_test": config['total_episodes_test']}


def train_final(config_file):
    config = read_config(config_file)
    agentes = list(config['agentes'].keys())
    semillas = config['semillas']
    # no sobrescribir resultados anteriores: si algo ya existe, no se empieza
    existentes = [model_filename(config_ejecucion(config, agente, seed))
                  for agente in agentes for seed in semillas]
    existentes = [f for f in existentes + [HARDWARE_FILENAME] if os.path.exists(f)]
    if existentes:
        print('Ya existen estos archivos; no se sobrescriben:', existentes)
        return
    print('Ordenador:', save_hardware())
    total = len(agentes) * len(semillas)
    n = 0
    t0 = time.time()
    for agente in agentes:
        for seed in semillas:
            n += 1
            # train_test guarda el modelo y el JSON (save_results) de esta ejecución
            result = train_test(config_ejecucion(config, agente, seed))
            results_test, tiempo_train = result[3], result[4]
            print('[{0}/{1}] {2} semilla {3} -> test {4} ({5:.1f} s de entrenamiento, {6:.1f} s en total)'.format(
                n, total, agente, seed, np.mean(results_test), tiempo_train, time.time() - t0))


if __name__ == "__main__":
    # uso: python -m scripts.entrenar_scripts.buscador_final [configs/final.yaml]
    config_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join('configs', 'final.yaml')
    train_final(config_file)
