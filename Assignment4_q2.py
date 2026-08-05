"""
0724 数字波束赋形

1. 单用户MIMO：
BS：32 元素线阵
User: 1个用户，每人16个接收天线
Channel：Rayleigh
BeamForming: SVD
Optimization: 功率注水（这里的对比baseline是功率平均分配的情况）

对信道SVD，分解为并行子信道，每个子信道之间注水
"""

import matplotlib.pyplot as plt
import numpy as np

from water_filling import WaterFilling

def _rayleigh_channel():
    channel = np.sqrt(0.5) * (np.random.randn(N_RX, N_TX) + 1j * np.random.randn(N_RX, N_TX))
    return channel

def _SVD(channel):
    U, sigmas, V_H = np.linalg.svd(channel)
    Sigma = U.conj().T @ channel @ V_H.conj().T
    Sigma = np.diag(Sigma)
    gains = np.abs(Sigma) ** 2 
    return gains

if __name__ == "__main__":
    global N_TX, N_RX
    N_TX = 32
    N_RX = 16

    N_Trials = 3000

    SNR_dB = np.arange(-20, 30, 5)

    rate_mean = np.zeros(len(SNR_dB))
    rate_WaterFilling = np.zeros(len(SNR_dB))

    from tqdm import tqdm

    for _ in tqdm(range(N_Trials)):
        channel = _rayleigh_channel()

        gains = _SVD(channel)

        for SNR_idx, SNR in enumerate(SNR_dB):
            SNR_linear = 10 ** (SNR / 10)

            mean_Pk = np.full(shape=len(gains), fill_value=1/len(gains))
            rate_mean[SNR_idx] += np.sum(
                np.log2(
                    1 + SNR_linear * gains * mean_Pk
                )
            )

            allocated_power, _, _ = WaterFilling(
                lambdas=gains,
                SNR=SNR_linear,
                nT=1
            )
            rate_WaterFilling[SNR_idx] += np.sum(
                np.log2(
                    1 + SNR_linear * gains * allocated_power
                )
            )

    rate_mean /= N_Trials
    rate_WaterFilling /= N_Trials

    plt.figure()

    plt.plot(SNR_dB, rate_mean, marker="o", label="Mean")
    plt.plot(SNR_dB, rate_WaterFilling, marker="o", label="WaterFilling")
    plt.grid()
    plt.legend()
    plt.xlabel("SNR [dB]")
    plt.ylabel("Capacity [bps/Hz]")
    plt.savefig(f"./figures/Assignment4_2.jpg", dpi=600)
    plt.show()
    plt.close()


# python Assignment4_q2.py




