# Notebook: seizure detection with SCTN, step by step

`seizure_detection_sctn.ipynb` shows the final system on one example patient (chb01), with a figure for every step:

1. The EEG recording
2. FFT of the channels
3. SCTN resonators: from EEG to spikes
4. Windows and spike counts
5. The SCTN classifier
6. The detection rule
7. Results on all 24 patients (read from saved result files)

## Files

| File | Content |
|---|---|
| `seizure_detection_sctn.ipynb` | The notebook |
| `sctn_seizure/config.py` | Channels, bands, resonator frequencies, window settings |
| `sctn_seizure/data.py` | Reading the EDF files and the seizure labels, filtering, minute selection |
| `sctn_seizure/resonators.py` | Input scaling, the SCTN resonator simulation, spike counts, spikegram |
| `sctn_seizure/classifier.py` | The SCTN classifier, its training, and the detection rule |
| `sctn_seizure/plots.py` | All the figures |
| `sctn_seizure/resonator_params.json` | Resonator parameters, exported from the SCTN library |
| `results/` | Saved results of the full experiments (for step 7) |

## Running on a local computer

1. Put the CHB-MIT files in `dataset/chbmit/` (for example `dataset/chbmit/chb01/chb01_03.edf`).
2. Install the packages: `pip install numpy scipy pandas matplotlib scikit-learn mne numba torch ipykernel`.
3. Open the notebook and run all the cells.

## Running in Google Colab

1. Open the notebook from GitHub in Colab (the badge at the top of the notebook).
2. The first cell connects to Google Drive and downloads the code. The EEG files are read from
   `MyDrive/Msc/Epileptic-Seizure-Classification/dataset/chbmit`. If your folder is different, change `DATA_DIR` in the settings cell.
3. Run all the cells.

## Running time

- Encoding the example recording: 1 to 4 minutes.
- Training one classifier (60 epochs): 2 to 5 minutes.
- The first run for a patient also encodes all the other recordings of the patient for the training (15 to 30 minutes), and saves them in `dataset/bins_cache/<patient>.npz`. The next runs read this file. To skip this step, copy the file `dataset/bins_cache/chb01.npz` from the computer that ran the experiments to the same place in the Drive.

## Checks

The code of the notebook was compared with the scripts of the full experiments (now in `archive/`) on patient chb01: the spike trains, the classifier input and the classifier output are identical.
