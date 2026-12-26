import numpy as np
import sounddevice as sd
import time
from scipy import signal # needed to add a Hamming window

# ======================================================
# USER PARAMETERS
# ======================================================

SAMPLE_RATE = 48000
BLOCK_SIZE  = 1024          # buffer size
FFT_SIZE    = 1024            # keep same as block size for clarity

LOW_CUT     = 2000.0            # Hz
HIGH_CUT    = 4000.0          # Hz

GAIN        = 1.0

# Hamming window
window = signal.windows.hamming(BLOCK_SIZE, sym=False)

# Hop size (for overlap and add)
HOP_SIZE = BLOCK_SIZE//2

oa = np.zeros(BLOCK_SIZE)
in_buf = np.zeros(BLOCK_SIZE)

# ======================================================
# AUDIO DEVICE SELECTION
# ======================================================

def choose_device():
    devices = sd.query_devices()

    print("\nAvailable audio devices:")
    for i, d in enumerate(devices):
        print(f"[{i}] {d['name']} | in:{d['max_input_channels']} out:{d['max_output_channels']}")

    in_dev = int(input("\nInput device index: "))
    out_dev = int(input("Output device index: "))

    in_ch = int(input("Input channels (1 or 2 recommended): "))
    out_ch = int(input("Output channels (1 or 2 recommended): "))

    return in_dev, out_dev, in_ch, out_ch

# ======================================================
# AUDIO CALLBACK (THE WHOLE DSP HAPPENS HERE)
# ======================================================

def audio_callback(indata, outdata, frames, time_info, status):
    """
    This function is called repeatedly by the audio engine.
    Each call processes one block of audio.
    """

    global oa, in_buf

    # --------------------------------------------------
    # 1. MIX INPUT TO MONO
    # --------------------------------------------------
    # indata shape: (frames, channels)
    x = np.zeros(frames)

    for i in range(frames):
        s = 0.0
        for ch in range(indata.shape[1]):
            s += indata[i, ch]
        x[i] = s / indata.shape[1] 



    # --------------------------------------------------
    # 2. FFT (time domain -> frequency domain)
    # --------------------------------------------------

    in_buf = np.concatenate((in_buf[HOP_SIZE:], x))
    X = np.fft.rfft(in_buf * window)

    # --------------------------------------------------
    # 3. HARD BAND FILTER
    # --------------------------------------------------
    X_filtered = np.zeros_like(X)
    #X_filtered = X  #for a feedback loop

    # Frequency resolution per bin
    bin_width = SAMPLE_RATE / FFT_SIZE # you have energy levels in the signal... every freq range - bin. Width decides the wideness of range
    # Then for ex. each of 100 of these contain 480 Hz range interval. Higher number of samples - higher freq resolution.
    # But when it's bigger, it takes longer to process - latency becomes bigger.

    
    
    # Loop over FFT bins
    for f in range(len(X)):
        # Frequency represented by bin k
        freq = f * bin_width # 0*50 1*50 2*50 .. position more or less
  
        ########################
        # START YOUR CODE HERE #
        ########################

    

        # Decide whether this frequency survives
        if freq >= LOW_CUT and freq <= HIGH_CUT: 
            X_filtered[f] = X[f]
        else:
            X_filtered[f] = 0 
    


        ########################
        # END YOUR CODE HERE #
        ########################
        


    # --------------------------------------------------
    # 4. INVERSE FFT (frequency -> time)
    # --------------------------------------------------
    y = np.fft.irfft(X_filtered) / 1.08



    # --------------------------------------------------
    # 5. APPLY GAIN
    # --------------------------------------------------
    for i in range(len(y)):
        y[i] *= GAIN

    # Overlap and Add
    oa += y
    oa_out = oa[:HOP_SIZE].copy()                              # finished samples
    oa = np.concatenate((oa[HOP_SIZE:], np.zeros(HOP_SIZE)))   # shift


    # --------------------------------------------------
    # 6. WRITE TO OUTPUT
    # --------------------------------------------------
    if outdata.shape[1] == 1:
        # mono output
        for i in range(frames):
            outdata[i, 0] = oa_out[i]
    else:
        # stereo output (duplicate mono)
        for i in range(frames):
            outdata[i, 0] = oa_out[i]
            outdata[i, 1] = oa_out[i]

# ======================================================
# MAIN
# ======================================================

def main():
    print("\nExplicit FFT Band Filter")
    print(f"FFT size: {FFT_SIZE}")
    print(f"Sample rate: {SAMPLE_RATE} Hz")
    print(f"Pass band: {LOW_CUT} – {HIGH_CUT} Hz\n")

    in_dev, out_dev, in_ch, out_ch = choose_device()

    with sd.Stream(
        samplerate=SAMPLE_RATE,
        blocksize=HOP_SIZE,
        device=(in_dev, out_dev),
        channels=(in_ch, out_ch),
        dtype="float32",
        callback=audio_callback,
    ):
        print("\nRunning... Ctrl+C to stop.")
        while True:
            time.sleep(0.5)

# ======================================================
# Entry point 
# ======================================================
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")