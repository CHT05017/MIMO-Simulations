"""
0724- 2*1 Alamouti, 2*2 V-BLAST

"""

import numpy as np
import matplotlib.pyplot as plt

from channels import Ray
from Diversity_Reciev_MRC import _to_bits, modulator

if __name__ == "__main__":
    mode = "QPSK"
    _BITS = {
        "BPSK": 1,
        "QPSK": 2,
        "8PSK": 3,
        "16QAM": 4
    }

    k = _BITS[mode]
    SNR_dB = np.arange(0, 31, 2)
    N_Blocks = 500000

    BER_Alamouti = np.zeros(len(SNR_dB))
    BER_VBLAST = np.zeros(len(SNR_dB))

    T_bits = np.random.randint(
        low=0, high=2, size=2 * N_Blocks * k
    )

    T_symbols, table, M = modulator(
        bit_sequence=T_bits,
        mod=mode
    )

    T_symbols = T_symbols.reshape(N_Blocks, 2) # 因为两根发射天线
    block_idx = np.arange(N_Blocks)

    def _detect(received, table):
        distance = np.abs(received[:, None] - table[None, :]) ** 2
        symbol = np.argmin(distance, axis=1)
        return symbol

    from tqdm import tqdm
    for SNR_idx, SNR in (enumerate(SNR_dB)):
        print(f"Processing SNR={SNR}dB")
        SNR_linear = 10 ** (SNR / 10)
        noise_sigma = np.sqrt(1 / (2 * SNR_linear))

        """2*1 Alamouti"""
        h = Ray(L=2*N_Blocks)
        h:np.ndarray
        h = h.reshape(N_Blocks, 2) # 信道在两个时隙中不变

        h1 = h[:, 0]
        h2 = h[:, 1]

        s1 = T_symbols[:, 0]
        s2 = T_symbols[:, 1]

        n1 = noise_sigma * (np.random.randn(N_Blocks) + 1j * np.random.randn(N_Blocks))
        n2 = noise_sigma * (np.random.randn(N_Blocks) + 1j * np.random.randn(N_Blocks))

        norm = np.sqrt(0.5)

        y1 = (h1 * s1 + h2 * s2) * norm + n1
        y2 = (-h1 * np.conj(s2) + h2 * np.conj(s1)) * norm + n2

        channel_power = np.abs(h1) ** 2 + np.abs(h2) ** 2 

        z1 = 1/norm * (np.conj(h1) * y1 + h2 * np.conj(y2)) / channel_power
        z2 = 1/norm * (np.conj(h2) * y1 - h1 * np.conj(y2)) / channel_power

        z1 = _detect(z1, table)
        #print(z1.shape)
        #exit()
        z2 = _detect(z2, table)

        detected = np.column_stack((z1, z2))
        detected = detected.ravel()

        R_bits = _to_bits(detected, k)
        R_bits = R_bits.ravel()

        wrong = T_bits != R_bits
        BER_Alamouti[SNR_idx] = np.mean(wrong)


        """VBLAST"""
        H = Ray(L=N_Blocks*2*2)
        H = H.reshape(N_Blocks, 2, 2)

        G = H / np.sqrt(2) # channel

        noise = noise_sigma * (np.random.randn(N_Blocks, 2) + 1j * np.random.randn(N_Blocks, 2))

        received = np.einsum("nrt,nt->nr", G, T_symbols) + noise

        W = np.linalg.pinv(G)

        Z = np.einsum("ntr,nr->nt", W, received)

        noise_enhancement = np.sum(np.abs(W) ** 2, axis=2)

        first_stream = np.argmin(noise_enhancement, axis=1)
        first_estimate = Z[block_idx, first_stream]
        first_detected = _detect(first_estimate, table)

        detected_VBLAST = np.empty((N_Blocks, 2), dtype=np.int64)
        detected_VBLAST[block_idx, first_stream] = first_detected

        first_channel = np.take_along_axis(G, first_stream[:, None, None], axis=2).squeeze(axis=2)

        residual = (received - first_channel * table[first_detected, None])

        second_stream = 1 - first_stream

        second_channel = np.take_along_axis(G, second_stream[:, None, None], axis=2).squeeze(axis=2)

        second_estimate = np.sum(np.conj(second_channel) * residual, axis=1) / np.sum(np.abs(second_channel) ** 2,
                axis=1)

        second_detected = _detect(second_estimate, table)

        detected_VBLAST[block_idx, second_stream] = second_detected
        R_bits = _to_bits(detected_VBLAST.ravel(), k).ravel()
        BER_VBLAST[SNR_idx] = np.mean(T_bits != R_bits)

    plt.figure()
    plt.semilogy(SNR_dB, BER_Alamouti, marker="o", label="Alamouti 2*1")
    plt.semilogy(SNR_dB, BER_VBLAST, marker="o", label="VBLAST 2*2")
    plt.xlabel("SNR [dB]")
    plt.ylabel("BER")
    plt.grid()
    plt.legend()
    import os
    import os.path as osp
    plt.savefig(f"./figures/Assignment3.jpg", dpi=600)
    plt.show()



# python Assignment3.py





