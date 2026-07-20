import wave
import struct
import math

filename = 'assets/beep.wav'
frequency = 880
sample_rate = 44100
duration = 0.25
amplitude = 16000
n_samples = int(sample_rate * duration)
with wave.open(filename, 'w') as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(sample_rate)
    for i in range(n_samples):
        value = int(amplitude * math.sin(2 * math.pi * frequency * i / sample_rate))
        wf.writeframes(struct.pack('<h', value))
print('created', filename)
