import time
import numpy as np
import mne
import asyncio
import itertools

import pandas
import tqdm
import os

from fontTools.ttx import process
from numba.cuda.simulator.kernelapi import andlock

import pickle as pkl
from pylsl import StreamInlet, resolve_stream
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from statistics import mean, stdev
from collections import Counter
import logging
logger = logging.getLogger(__name__)


def load_models():
    logger.info('Loading models for the emotion recognition.')
    model_emotion_q1 = pkl.load(open('models/emotion_model_label_10sec_1', 'rb'))
    models_1 = []
    for file in model_emotion_q1:
        models_1.append(model_emotion_q1[file][4])

    model_emotion_q2 = pkl.load(open('models/emotion_model_label_10sec_2', 'rb'))
    models_2 = []
    for file in model_emotion_q2:
        models_2.append(model_emotion_q2[file][4])

    model_emotion_q3 = pkl.load(open('models/emotion_model_label_10sec_3', 'rb'))
    models_3 = []
    for file in model_emotion_q3:
        models_3.append(model_emotion_q3[file][4])

    model_emotion_q4 = pkl.load(open('models/emotion_model_label_10sec_4', 'rb'))
    models_4 = []
    for file in model_emotion_q4:
        models_4.append(model_emotion_q4[file][4])

    logger.info("Models for the emotion recognition loaded.")
    return models_1, models_2, models_3, models_4

# function to apply a specific model to a specific sample
def process_epoch(model, sample):
    return model.predict_proba(sample)

def control_class(y_proba):
    mean = np.mean(y_proba, axis=1)
    std = np.std(y_proba, axis=1)

    return mean, std

def control_class_label(y_pred_emotion_1_mean_, y_pred_emotion_2_mean_,
                        y_pred_emotion_3_mean_, y_pred_emotion_4_mean_, threshold):
    emotion = np.array([y_pred_emotion_1_mean_[0], y_pred_emotion_2_mean_[0],
                        y_pred_emotion_3_mean_[0], y_pred_emotion_4_mean_[0]])

    idx = np.argmax(emotion)
    labels_proba = emotion[idx]

    if labels_proba > threshold:
        if idx == 0: labels = 1
        if idx == 1: labels = 2
        if idx == 2: labels = 3
        if idx == 3: labels = 4
        mean_baseline = 0
        std_baseline = 0

    else:
        labels = 5
        baseline = [y_pred_emotion_1_mean_[1], y_pred_emotion_2_mean_[1],
                    y_pred_emotion_3_mean_[1], y_pred_emotion_4_mean_[1]]
        mean_baseline = mean(baseline)
        std_baseline = stdev(baseline)

    return labels, mean_baseline, std_baseline

class SignalRecorder:
    def __init__(self):
        self.streams = resolve_stream('type', 'EEG')
        self.inlet = StreamInlet(self.streams[0])
        self.l_freq = 1
        self.h_freq = 45
        self.eeg = []
        self.control = True
        self.epochs = None
        self.model_q1, self.model_q2, self.model_q3, self.model_q4 = load_models()
        self.y_pred_emotion_1 = []
        self.y_pred_emotion_2 = []
        self.y_pred_emotion_3 = []
        self.y_pred_emotion_4 = []
        self.labels_per_epoch = []

    async def eeg_recording(self):
        self.inlet.flush()
        try:
            while True:
            # for i in range(10):
                sample, timestamp = self.inlet.pull_sample()
                if sample:
                    self.eeg.append(sample)
                await asyncio.sleep(0.001)
        except asyncio.CancelledError:
            print("Task was cancelled!")
            raise


    def generate_raw(self):
        # create raw
        eeg = np.array(self.eeg)[:,0:4].T
        eeg = eeg * 1e-6
        ch_names = ['AF3', 'TP9', 'TP10', 'AF4']
        ch_types = ['eeg', 'eeg', 'eeg', 'eeg']
        sfreq = 256.0
        info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=ch_types)
        raw = mne.io.RawArray(eeg, info)
        raw.set_montage('standard_1020')
        self.epochs = mne.make_fixed_length_epochs(raw, duration=5.1, preload=True)  # 5 seconds for each epoch to predict the emotion
        if len(self.epochs) > 4:
            logger.info(f"Obtained {np.array(self.epochs)} epochs. Using the last 4 epochs from shape {np.array(self.epochs).shape}.")
            self.epochs = self.epochs[-4:]
        self.epochs = self.epochs.filter(l_freq=self.l_freq, h_freq=self.h_freq).get_data()[:,:,:1281] # each epoch dimension min 1x4x1281
        # self.epochs.plot(block=True)


    def emotion_prediction(self):
        max_workers = int(os.cpu_count()/2)
        logger.info(f"Using {max_workers} workers.")
        for idx in range(self.epochs.shape[0]):
            epoch_rec = np.expand_dims(self.epochs[idx], axis=0)
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                futures_q1 = [
                    executor.submit(process_epoch, q1_model, epoch)
                    for q1_model, epoch in itertools.product(self.model_q1, [epoch_rec])
                ]
                self.y_pred_emotion_1.append([future_q1.result() for future_q1 in futures_q1]) # List[np.array]
                futures_q2 = [
                    executor.submit(process_epoch, q2_model, epoch)
                    for q2_model, epoch in itertools.product(self.model_q2, [epoch_rec])
                ]
                self.y_pred_emotion_2.append([future_q2.result() for future_q2 in futures_q2])
                futures_q3 = [
                    executor.submit(process_epoch, q3_model, epoch)
                    for q3_model, epoch in itertools.product(self.model_q3, [epoch_rec])
                ]
                self.y_pred_emotion_3.append([future_q3.result() for future_q3 in futures_q3])
                futures_q4 = [
                    executor.submit(process_epoch, q4_model, epoch)
                    for q4_model, epoch in itertools.product(self.model_q4, [epoch_rec])
                ]
                self.y_pred_emotion_4.append([future_q4.result() for future_q4 in futures_q4])
        logger.info("Ending emotion prediction.")


    def computing_labels(self):
        logger.info("Voting for the actual quadrant for each epoch.")
        for idx_epoch in range(len(self.epochs)):
            y_pred_emotion_1 = np.concatenate(self.y_pred_emotion_1[idx_epoch])
            y_pred_emotion_1 = np.expand_dims(y_pred_emotion_1, axis=0)
            y_pred_emotion_1_mean, y_pred_emotion_1_std = np.squeeze(control_class(y_pred_emotion_1))

            y_pred_emotion_2 = np.concatenate(self.y_pred_emotion_2[idx_epoch])
            y_pred_emotion_2 = np.expand_dims(y_pred_emotion_2, axis=0)
            y_pred_emotion_2_mean, y_pred_emotion_2_std = np.squeeze(control_class(y_pred_emotion_2))

            y_pred_emotion_3 = np.concatenate(self.y_pred_emotion_3[idx_epoch])
            y_pred_emotion_3 = np.expand_dims(y_pred_emotion_3, axis=0)
            y_pred_emotion_3_mean, y_pred_emotion_3_std = np.squeeze(control_class(y_pred_emotion_3))

            y_pred_emotion_4 = np.concatenate(self.y_pred_emotion_4[idx_epoch])
            y_pred_emotion_4 = np.expand_dims(y_pred_emotion_4, axis=0)
            y_pred_emotion_4_mean, y_pred_emotion_4_std = np.squeeze(control_class(y_pred_emotion_4))

            label, mean_baseline, std_baseline = control_class_label(y_pred_emotion_1_mean,
                                                                      y_pred_emotion_2_mean,
                                                                      y_pred_emotion_3_mean,
                                                                      y_pred_emotion_4_mean,
                                                                      threshold=0.5)
            self.labels_per_epoch.append(label)

    def prevalent_label(self):
        frequency = Counter(self.labels_per_epoch)
        max_freq = max(frequency.values())
        most_frequent = [key for key, count in frequency.items() if count == max_freq]
        for label in reversed(self.labels_per_epoch):
            if label in most_frequent:
                logger.info(f"Prevalent quadrant: {label}.")
                return label