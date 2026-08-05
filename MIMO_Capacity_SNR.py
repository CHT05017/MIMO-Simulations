"""
0722 不同天线配置下的MIMO信道遍历容量

"""

import numpy as np
import matplotlib.pyplot as plt


if __name__ == "__main__":
    SNR_dB = np.arange(0, 21, 5)
    SNR_Linear = 10 ** (SNR_dB / 10)

    N_iter = 5000
    norm = np.sqrt(0.5)

    MIMOs = [
        (4, 4),
        (2, 2),
        (1, 1),
        (1, 2),
        (2, 1)
    ]

    capacity = np.zeros(shape=(len(MIMOs), len(SNR_Linear)))

    for idx, (NT, NR) in enumerate(MIMOs):
        n = min(NT, NR)
        I = np.eye(n)
        print(f"Processing N_T={NT}, N_R={NR}")

        for iter in range(N_iter):

            # Rayleigh MIMO 信道，信道元素服从 CN(0, 1)
            H = norm * (np.random.randn(NR, NT) + 1j * np.random.randn(NR, NT))

            if NR >= NT:
                HH = H.conj().T @ H
            else:
                HH = H @ H.conj().T

            for SNR_idx, SNR in enumerate(SNR_Linear):
                mid = I + SNR / NT * HH
                capacity[idx, SNR_idx] += np.log2(np.real(np.linalg.det(mid))) # + 是因为求的是遍历容量，需要长期平均. np.real()的目的是修正极小的虚部误差
    
    capacity = capacity / N_iter

    plt.figure()

    for idx, antenna in enumerate(MIMOs):
        NT, NR = antenna
        plt.plot(SNR_dB, capacity[idx], marker="o", label=f"NT={NT}, NR={NR}")

    plt.grid()
    plt.xlabel("SNR [dB]")
    plt.ylabel("Capacity [bps/hz]")
    plt.legend()
    plt.savefig(f"./figures/MIMO_Capacity_vs_SNR.jpg", dpi=600)
    plt.show()

# python MIMO_Capacity_SNR.py