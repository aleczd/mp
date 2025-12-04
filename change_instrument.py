""" ------------------------------------ IMPORTS --------------------------------------------"""
import librosa
import sys
from mido import *
from midiutil.MidiFile import MIDIFile   
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import IPython.display as ipd
import datetime
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import StepLR

""" ------------------------------------ CONSTANTS --------------------------------------------"""

MAESTRO_DIR = "C:/Users/alecz/Downloads/maestro-v1.0.0/maestro-v1.0.0"    # The path to the MAESTRO dataset
BATCH_SIZE = 8                                                            # The batch dimension
WINDOW_SIZE = 2048                                                        # no. of samples in each window
HOP_SIZE = 512                                                            # no. of samples in each hop (generates a frame)
SAMPLE_RATE = 16000                                                       # Sample rate (16kHz used in original paper: https://arxiv.org/pdf/1710.11153.pdf)

MEL_BINS = 229                                                            # Number of frequency bins in mel spectrogram
MEL_MINF = 30                                                             # Minimum frequency in mel spectrogram
MEL_MAXF = SAMPLE_RATE // 2                                               # Maximum frequency in mel spectrogram
ALPHA = 48                                                                # Determines the channel width of the Onsets & Frames network

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'                   # Set the device to GPU for accelerated training/inference

ONSET_LENGTH=512                                                          # no. of samples in 1 quantized onset (= Hop size for simplicity)
OFFSET_LENGTH=512                                                         # no. of samples in 1 quantized offset (= Hop size for simplicity)
HOPS_IN_ONSET = ONSET_LENGTH // HOP_SIZE                                  # no. of hops in a quantized onset (= 1 for simplicity)
HOPS_IN_OFFSET = OFFSET_LENGTH // HOP_SIZE                                # no. of hops in a quantized offset (= 1 for simplicity)


MIN_MIDI = 21                                                             # MNN for A0, the lowest note possible on a piano
MAX_MIDI = 108                                                            # MNN for C8, the highest note possible on a piano
FRAME_DIM = 20 * SAMPLE_RATE // HOP_SIZE                                  # The number of frames in 20 seconds of a recording (used to create snippets for training in batches)


""" ------------------------------------ FUNCTIONS --------------------------------------------"""

def compute_mel(file):
    # Load the file
    x, _ = librosa.load(file, sr=SAMPLE_RATE)

    # Compute the STFT complex coefficients
    x = librosa.stft(x, 
                 n_fft=WINDOW_SIZE,
                 hop_length=HOP_SIZE,
                 win_length=WINDOW_SIZE,
                 window="hann")

    # Extract the magnitudes of each frequency component
    x = np.abs(x)

    # Build the mel spectrogram
    x = librosa.feature.melspectrogram(S=x, 
                                       sr=SAMPLE_RATE, 
                                       n_fft=WINDOW_SIZE,
                                       hop_length=HOP_SIZE,
                                       win_length=WINDOW_SIZE,
                                       window="hann",
                                       n_mels=MEL_BINS,
                                       fmin=MEL_MINF,
                                       fmax=MEL_MAXF
                                       )
    
    # Rescale from power to dB (log)
    return librosa.power_to_db(x, ref=np.max)


def convert_to_midi(ons, frm, vel, aff):
    # Binary Threshold at 0.5
    ons = (ons > 0.5).to(float)
    frm = (frm > 0.5).to(float)

    # Initialise onset/offset/note/velocity arrays
    onsets = []
    offsets = []
    notes = []
    velocities = []

    # Iterate through the nonzero entries in the onsets 
    for i in ons.nonzero():
        f = i[0].item()
        n = i[1].item()

        # The onset/offset/velocity information according to onset predictions
        onset = f
        offset = f
        vels = []

        # Iterate through frames to find where the offset frame is
        # If there is an onset or a frame activation still, then the offset hasn't yet occured
        while ons[offset, n].item() or frm[offset, n].item():

            # The first iteration of the offset finds the onset, so we update it's velocity
            if ons[offset, n].item():
                vels.append(vel[offset, n].item())
            offset += 1

            # Stop the search without finding an offset if you finish searching the frames
            if offset == ons.shape[0]:
                break

        # Add the entry's info to the MIDI arrays
        if offset > onset:
            # Extract 'continous' time data
            onsets.append((onset + aff) * 512 / SAMPLE_RATE) 
            offsets.append((offset + aff) * 512 / SAMPLE_RATE)
            # Extract MNN of note
            notes.append(n + MIN_MIDI) 
            if len(vels) > 0:
                # Convert the velocities back to the 0-127 range
                velocities.append(np.clip(np.mean(vels) * 128, 0, 127))
            else:
                velocities.append(0)
    
    # Convert the MIDI into the same format as above
    res =  np.transpose(np.concatenate((np.asarray(onsets), np.asarray(offsets),
                        np.asarray(notes), np.asarray(velocities)),
                        axis=0).reshape((4,-1)),
                        (1,0))
    return res


def change_instrument(seq, ins, save=True):

    if (not isinstance(ins, int)) or (not (0 <= ins < 128)):
        print("Oh dear, that isn't an available instrument!\nPlease try again...\n")
        sys.exit()


    # Create a 1 track midi file (deinterleave as False to prevent indefinite notes)
    midi_file = MIDIFile(1, deinterleave=False)
    track = 0

    # Initialise the time to 0, and use one channel (0)
    t = 0
    channel = 0

    # Set the tempo to 60 so the timing information can match up
    # Arbitrary track naming
    midi_file.addTempo(track, t, 60)
    midi_file.addTrackName(track, t, "Track")
    midi_file.addProgramChange(track, channel, t, ins)

    # Iterate through the sequence and add the notes
    for i in seq:
        onset = i[0]
        duration = i[1] - onset
        pitch = int(i[2])
        velocity = int(i[3])
        midi_file.addNote(track, channel, pitch, onset, duration, velocity, )
    
    if save:
        # Save the .mid extension file
        name = "recording"+datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        with open(name+".mid", "wb") as file:
            midi_file.writeFile(file)





""" ------------------------------------ CLASSES --------------------------------------------"""

class ConvNet(nn.Module):

    def __init__(self, in_feat, out_feat):
        super(ConvNet, self).__init__()

        
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, out_feat // 16, 3, 1, 1),
            nn.BatchNorm2d(out_feat // 16),
            nn.ReLU()
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_feat // 16, out_feat // 16, 3, 1, 1),
            nn.BatchNorm2d(out_feat // 16),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),
            nn.Dropout(0.25)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(out_feat // 16, out_feat // 8, 3, 1, 1),
            nn.BatchNorm2d(out_feat // 8),
            nn.ReLU(),
            nn.MaxPool2d((1, 2)),
            nn.Dropout(0.25)
        )
        self.dense = nn.Sequential(
            # Note: in_feat // 4 from max pooling twice
            nn.Linear((out_feat // 8) * (in_feat // 4), out_feat),
            nn.Dropout(0.5)
        )


    def forward(self, x):
        # Reshape image input to 1 x Frames x Mel Bins
        x = x.view(x.size(0), 1, x.size(1), x.size(2))
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        
        # Swap the channel and frame dimensions so you can flatten the batch and frame dim here
        x = x.transpose(1, 2).flatten(start_dim=2, end_dim=3)
        x = self.dense(x)
        return x
    
class BiLSTM(nn.Module):

    def __init__(self, in_feat, rec_feat):
        super(BiLSTM, self).__init__()
        self.rnn = nn.LSTM(in_feat, rec_feat, bidirectional=True)
    
    def forward(self, x):
        return self.rnn(x)[0]
    
class OnsetsFrames(nn.Module):
    def __init__(self, in_feat, out_feat, alpha):
        super(OnsetsFrames, self).__init__()

        # Set the complexity of the model
        self.size = alpha * 16

        # The onset detector
        # First uses the convolution stack to extract meaningful features for
        # the RNN to further analyse. A final dense layer and sigmoid activation is used
        self.onset_stack = nn.Sequential(
            ConvNet(in_feat, self.size),
            BiLSTM(self.size, self.size // 2),
            nn.Linear(self.size, out_feat),
            nn.Sigmoid()
        )

        # Similar to the onset detector, but is used to detect note offset events
        self.offset_stack = nn.Sequential(
            ConvNet(in_feat, self.size),
            BiLSTM(self.size, self.size // 2),
            nn.Linear(self.size, out_feat),
            nn.Sigmoid()
        )

        # The frame stack only uses convolutions to analyse the entire frame 
        # This determines (along with the onset and offsets) which pitches activate
        self.frame_stack = nn.Sequential(
            ConvNet(in_feat, self.size),
            nn.Linear(self.size, out_feat),
            nn.Sigmoid()
        )

        # This combined stack analyses the onset, offset and frame stack results to 
        # determine wether or not an event is activated
        self.final_stack = nn.Sequential(
            BiLSTM(out_feat * 3, self.size // 2),
            nn.Linear(self.size, out_feat),
            nn.Sigmoid()
        )

        # A separate stack to predict note velocities
        self.vel_stack = nn.Sequential(
            ConvNet(in_feat, self.size),
            nn.Linear(self.size, out_feat)
        )


    def forward(self, x):
        x_onset = self.onset_stack(x)
        x_offset = self.offset_stack(x)
        x_frame = self.frame_stack(x)

        # Condition the pitch activation stack (frame stack) with the onset/offset predictions
        x_combined = torch.cat([x_onset.detach(), x_offset.detach(), x_frame], dim=-1)

        # Obtain final predictions
        x_final = self.final_stack(x_combined)
        x_vel = self.vel_stack(x)
        return (x_onset, x_offset, x_frame, x_final, x_vel)
    

    # This method is used to setup the pipeline for audio to midi transcription
    def transcribe(self, file):
        
        # Convert audio to the mel-spectrogram
        mel = torch.from_numpy(compute_mel(file)).unsqueeze(0).transpose(1,2)

        # Something meant to store the MIDI data as we extract it
        trans = []
        
        # Apply Onsets and Frames in batches (to avoid memory crashes)
        for i in range(0, mel.size(1), FRAME_DIM):
            inp = mel[:, i:i+FRAME_DIM,:]
            out = self(inp)
            
            # Convert the network's output to MIDI data
            ons = out[0].squeeze()
            frm = out[3].squeeze()
            vel = out[-1].squeeze()
            midi = convert_to_midi(ons, frm, vel, i)

            # Update the MIDI storage
            if isinstance(trans, list):
                trans = midi
            else:
                trans = np.concatenate((trans, midi), axis=0)
        
        return trans

   


""" ------------------------------------ SCRIPT --------------------------------------------"""




def main():
    if len(sys.argv) != 3:
        print("\n\nPlease run the program in the following way:\n\n\t\t python change_instrument.py <input> <instrument>\n")
        print("...where <input> is the relative path to the audio file you wish to be converted")
        print("... and <instrument> is the MIDI program number of the instrument you wish to render\n")
        sys.exit()

    # Load the model parameters to build the transcriber
    model = OnsetsFrames(MEL_BINS, MAX_MIDI - MIN_MIDI + 1, 48)
    model.load_state_dict(torch.load("model_26_82")["state_dict"])
    model.eval()

    # Try transcribing the file
    try:
        transcription = model.transcribe(sys.argv[1])
    except:
        print("\n\n\tOh no, we were unable to find that file! Please try again...\n\n")
        sys.exit()

    # Try changing the instrument
    try:
        change_instrument(transcription, int(sys.argv[2]), save=True)
    except:
        print("\n\n\tInvalid MIDI Program number for the instrument. Please try again...\n\n")
        sys.exit()

    # Succesful Transcription
    print("\n\n\t\tSuccess! Your file has been saved!\n\n")
    
main()

