"""
0724 数字波束赋形

1. 多用户MIMO：
BS：32 元素线阵
User: 3个用户，每人一个接收天线
Channel：Rayleigh
BeamForming: ZF
Optimization: 功率注水（这里的对比baseline是功率平均分配的情况）

重点在于解决用户之间的干扰
"""
import numpy as np
import matplotlib.pyplot as plt
from water_filling import WaterFilling
from channels import Rice

def _rayleigh_channel():
    NLOS = np.sqrt(0.5) * (np.random.randn(N_USER, N_TX) + 1j * np.random.randn(N_USER, N_TX))
    return NLOS

def _ZF(channel:np.ndarray):
    """
    W = H^H (HH^H)^{-1}
    """
    _Hermite = lambda H: H.conj().T
    W = _Hermite(channel) @ np.linalg.pinv(channel @ _Hermite(channel))

    norm = np.linalg.norm(W, axis=0, keepdims=True)
    W = W / norm

    HW = channel @ W

    gain = (np.abs(np.diag(HW))) ** 2 
    return gain

if __name__ == "__main__":
    global N_TX, N_USER
    N_TX = 32
    N_USER = 3

    N_Trials = 5000

    SNR_dB = np.arange(-20, 31, 5)

    rate_mean = np.zeros(len(SNR_dB)) # 功率均分时的情况
    rate_WaterFilling = np.zeros(len(SNR_dB)) # 注水时的情况

    from tqdm import tqdm
    for _ in tqdm(range(N_Trials)):
        # channel = _rayleigh_channel()
        channel = _rayleigh_channel()

        gain = _ZF(channel=channel)

        for SNR_idx, SNR in enumerate(SNR_dB):
            SNR_linear = 10 ** (SNR / 10)

            mean_power = np.full(shape=N_USER, fill_value=1/N_USER)
            rate_mean[SNR_idx] += np.sum(
                np.log2(
                    1 + SNR_linear * gain * mean_power
                )
            )

            allocated_power, _, _ = WaterFilling(
                lambdas=gain,
                SNR=SNR_linear,
                nT=1
            )
            rate_WaterFilling[SNR_idx] += np.sum(
                np.log2(
                    1 + SNR_linear * gain * allocated_power
                )
            )

    rate_mean = rate_mean / N_Trials
    rate_WaterFilling /= N_Trials

    plt.figure()

    plt.plot(SNR_dB, rate_mean, marker="o", label="Mean")
    plt.plot(SNR_dB, rate_WaterFilling, marker="o", label="WaterFilling")
    plt.grid()
    plt.legend()
    plt.xlabel("SNR [dB]")
    plt.ylabel("Capacity [bps/Hz]")
    plt.savefig(f"./figures/Assignment4_1.jpg", dpi=600)
    plt.show()
    plt.close()
    

# python Assignment4.py






