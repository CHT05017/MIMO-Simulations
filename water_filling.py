"""
0721 Water Filling
"""

import numpy as np
import matplotlib.pyplot as plt

def WaterFilling(lambdas, SNR, nT):
    """
    Args:
    - lambdas: MIMO信道特征值（奇异值的平方）/ MIMO特征信道增益
    - SNR：信噪比（线性值，非 dB单位）
    - nT：总发射天线数量/总发射功率约束

    Returns:
    - 每个 eigenmode 分到多少功率
    - 水位
    - 噪声底  
    """
    if type(lambdas) is not np.ndarray:
        lambdas = np.asarray(lambdas, dtype=float)
    assert np.all(lambdas >= 0) and SNR >= 0 and nT >= 0

    noise_floor = nT / (SNR * lambdas)
    order = np.argsort(noise_floor) # 先给最好的信道注水. 强信道 lambda 大，噪声底低

    # 寻找激活信道数量
    # 第一次，active_cnt=1, 只使用 lambda_1
    # 第二次，active_cnt=2, 只使用 lambda_1 和 lambda_2
    for active_cnt in range(1, len(lambdas) + 1):
        active = order[:active_cnt]

        # water_level (\mu) 的推导：
        # 由功率约束： \sum_i (\mu_i - N_i) = n_T
        # 展开：k \mu - \sum N_i = n_T
        # 所以：\mu = \frac{n_T + \sum N_i}{k}，其中 k 是激活信道数量
        water_level = (nT + np.sum(noise_floor[active])) / active_cnt

        # 判断是否应该加入下一个信道。停止条件为：
        # 情况1：所有信道都已经考虑
        # 情况2：水面低于下一个信道的噪声底，说明水不会淹没他。此时再分配就得到负功率，因此应当关闭
        if active_cnt == len(lambdas) or water_level <= noise_floor[order[active_cnt]]:
            break

    gamma = np.maximum(water_level - noise_floor, 0.0)

    return gamma, water_level, noise_floor

def capcacity(lambdas, gamma, SNR, nT):
    """
    MIMO 信道容量，bit/s/Hz
    """
    return np.sum(
        np.log2(1 + SNR * np.asarray(lambdas) * gamma / nT)
    )


def draw(
        lambdas:np.ndarray,
        nT:int,
        SNR:int,
):
    """
    Args:
    - SNR: dB 单位    
    """

    SNR = 10 ** (SNR / 10)
    gamma, water_level, noise_floor = WaterFilling(
        lambdas=lambdas,
        SNR=SNR,
        nT=nT
    )

    sub_channels = np.arange(1, len(lambdas)+1)

    plt.figure()

    plt.bar(sub_channels, noise_floor, width=1.0, label="noise floors", alpha=0.7)
    plt.axhline(water_level, label="water level")
    plt.bar(sub_channels, gamma, label="allocated power",width=1.0,  alpha=0.5)

    plt.grid(alpha=0.7)
    plt.legend()
    plt.savefig(f"./figures/WaterFilling.jpg", dpi=600)
    plt.show()

if __name__ == "__main__":
    # lambdas = np.array([4.0, 1.5, 0.5, 0.08])
    data = np.random.ranf(10) * 20
    lambdas = np.array(data)
    nT = 30
    SNR = 5
    draw(lambdas, nT, SNR)

# python water_filling.py







