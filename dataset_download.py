import os
import sys
import shutil
import subprocess
import importlib.util
from pathlib import Path
ROOT = Path(os.environ.get('FAIRLORA_ROOT', '/content/drive/MyDrive/AD_FTD_Multimodal_FairLoRA_Project'))
RAW = ROOT / '01_data/raw'
EEG_ADFTD = RAW / '01_OpenNeuro_ds004504_AD_FTD_EEG'
PEARL = RAW / '02_PEARL_Neuro_Multimodal'

def ensure_packages(packages):
    missing = [package for module, package in packages.items() if importlib.util.find_spec(module) is None]
    if missing:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *missing], check=True)

def mount_drive():
    if str(ROOT).startswith('/content/drive/'):
        try:
            from google.colab import drive
        except ImportError:
            if not Path('/content/drive/MyDrive').exists():
                raise RuntimeError('Set FAIRLORA_ROOT to a writable local project directory.')
        else:
            if not Path('/content/drive/MyDrive').exists():
                drive.mount('/content/drive', force_remount=False)
    ROOT.mkdir(parents=True, exist_ok=True)

def sync_dataset(source, destination, includes=None):
    destination.mkdir(parents=True, exist_ok=True)
    command = ['aws', 's3', 'sync', source, str(destination), '--no-sign-request']
    if includes:
        command.extend(['--exclude', '*'])
        for pattern in includes:
            command.extend(['--include', pattern])
    subprocess.run(command, check=True)

def verify_download():
    import pandas as pd
    d1 = pd.read_csv(EEG_ADFTD / 'participants.tsv', sep='\t')
    d2 = pd.read_csv(PEARL / 'participants.tsv', sep='\t')
    if len(d1) != 88 or d1['Group'].value_counts().to_dict() != {'A': 36, 'F': 23, 'C': 29}:
        raise ValueError('Unexpected ds004504 cohort; verify the dataset release.')
    if len(d2) != 192 or not d2['participant_id'].is_unique:
        raise ValueError('Unexpected PEARL-Neuro cohort; verify the dataset release.')
    if not (EEG_ADFTD / 'derivatives').is_dir():
        raise FileNotFoundError('Missing ds004504 derivative EEG recordings.')
    for directory in (EEG_ADFTD, PEARL):
        print(f'Dataset available: {directory}')

def main():
    mount_drive()
    ensure_packages({'awscli': 'awscli', 'pandas': 'pandas'})
    if shutil.which('aws') is None:
        raise RuntimeError('AWS CLI is not available on PATH.')
    sync_dataset('s3://openneuro.org/ds004504', EEG_ADFTD)
    sync_dataset('s3://openneuro.org/ds004796', PEARL, ['README', 'CHANGES', 'dataset_description.json', 'participants.tsv', 'participants.json', 'genetic_info.json', 'task-rest_eeg.json', 'task-rest_events.json', 'sub-*/eeg/*task-rest*', 'sub-*/eeg/*electrodes.tsv', 'sub-*/eeg/*coordsystem.json', 'sub-*/func/*task-rest*', 'sub-*/fmap/*'])
    verify_download()
if __name__ == '__main__':
    main()
