"""
0723 
a) BER and throughput performance of point-to-point communication with different modulation, e.g. PSK, QAM, under
b) Gaussian channel
c) Rayleigh channel
d) Plus pathloss and shadowing

"""

import numpy as np
import matplotlib.pyplot as plt

from channels import Ray
from Diversity_Reciev_MRC import modulator, _to_bits
from typing import Literal

def run_for_current_modulation_and_channel(modulation, channel:Literal["AWGN", "Rayleigh", "Rayleigh+Pathloss+Shadowing"]):
    k = bits[modulation]

    T_bits = np.random.randint(low=0, high=2, size=N_symbols*k)
    T_symbols, table, M = modulator(bit_sequence=T_bits, mod=modulation)

    ber = np.zeros(len(EbN0_dB))
    from tqdm import tqdm
    for SNR_idx, SNR in tqdm(enumerate(EbN0_dB), desc=f"{modulation}-{channel}", total=len(EbN0_dB)):
        EbN0 = 10 ** (SNR / 10)
        EsN0 = k * EbN0

        norm = np.sqrt(1 / (2 * EsN0))
        noise = norm * (np.random.randn(N_symbols) + 1j * np.random.randn(N_symbols))

        if channel == "AWGN":
            h = np.ones(N_symbols, dtype=complex)
        elif channel == "Rayleigh":
            h = Ray(N_symbols)
        elif channel == "Rayleigh+Pathloss+Shadowing":
            h = Ray(N_symbols)
            h:np.ndarray
            h = h.reshape(N_shadow_blocks, -1)

            pathloss_dB = 10 * pathloss_exp * np.log10(d / d0) + \
                shadowing_sigma * np.random.randn(N_shadow_blocks, 1)

            amplitude_gain = 10 ** (-pathloss_dB / 20)

            h = (h * amplitude_gain).ravel()

        received = h * T_symbols + noise
        received = received / h # 均衡一下

        distance = np.abs(received[:, None] - table[None, :]) ** 2 

        detected_indices = np.argmin(distance, axis=1)
        R_bits = _to_bits(detected_indices, bits_per_symbol=int(np.log2(M))).ravel()

        ber[SNR_idx] = np.mean(T_bits != R_bits)

    cur_throughput = k * (1 - ber) # bit/s/Hz
    return ber, cur_throughput



if __name__ == "__main__":
    bits = {
        "BPSK": 1,
        "QPSK": 2,
        "8PSK": 3,
        "16QAM": 4,
    }

    modulations = list(bits.keys())
    channels = [
        "AWGN", "Rayleigh", "Rayleigh+Pathloss+Shadowing"
    ]

    EbN0_dB = np.arange(0, 31, 2)
    global N_symbols
    N_symbols = 3000000

    fc = 3.0e9
    d0 = 10.0
    d = 40.0

    pathloss_exp = 3.0
    shadowing_sigma = 4
    N_shadow_blocks = 6000

    BER = np.zeros((len(channels), len(modulations), len(EbN0_dB)))

    throughput = np.zeros_like(BER)

    for channel_idx, channel in enumerate(channels):
        for modulation_idx, modulation in enumerate(modulations):
            BER[channel_idx, modulation_idx], throughput[channel_idx, modulation_idx] = \
            run_for_current_modulation_and_channel(modulation=modulation, channel=channel)

    plt.figure(figsize=(10,10))
    for channel_idx, channel in enumerate(channels):
        for modulation_idx, modulation in enumerate(modulations):
            plt.semilogy(EbN0_dB, BER[channel_idx, modulation_idx], marker="o", label=f"{modulation}-{channel}")

    plt.xlabel(f"Eb / N0 [dB]")
    plt.ylabel(f"BER")
    plt.grid()
    plt.legend()

    import os.path as osp
    import os
    root = f"./figures"
    if not osp.exists(root):
        os.makedirs(root, exist_ok=True)

    plt.savefig(osp.join(root, "Assignment1_BER.jpg"), dpi=600)
    plt.show()
    plt.close()

    plt.figure(figsize=(10,10))
    for channel_idx, channel in enumerate(channels):
        for modulation_idx, modulation in enumerate(modulations):
            plt.plot(EbN0_dB, throughput[channel_idx, modulation_idx], marker="o", label=f"{modulation}-{channel}")

    plt.xlabel(f"Eb / N0 [dB]")
    plt.ylabel(f"Throughput")
    plt.grid()
    plt.legend()
    plt.savefig(osp.join(root, "Assignment1_Throughput.jpg"), dpi=600)
    plt.show()
    plt.close()


# python Assignment1.py

    
    


