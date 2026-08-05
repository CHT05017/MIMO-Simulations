"""0720: 路径损耗"""

import math
import pint
import numpy as np

def PathLoss(fc, dist, Gt=None, Gr=None):
    """
    自由空间路径损耗

    ARGS:
    fc: 载波频率 Hz
    dist: BS和MS间的距离 m
    Gt: 发射机天线增益 dB
    Gr: 接收机天线增益 dB

    Return:
    pathloss dB

    """

    lamda = 3e8 / fc
    tmp = lamda / (4 * np.pi * dist)

    if Gt is not None:
        tmp = tmp * np.sqrt(Gt)

    if Gr is not None:
        tmp = tmp * np.sqrt(Gr)

    return -20 * np.log10(tmp)


def PathLoss_Logdist(fc, d, d0, n, sigma=None):
    """
    对数路径损耗模型与阴影效应

    ARGS:
    - fc: 载波频率 Hz
    - d: BS和MS间的距离 m
    - d0: 参考距离 m
    - n: 路径损耗指数
    - sigma: 方差

    RETURN:
    - pathloss: 路径损耗 dB
    """

    lamda = 3e8 / fc

    PL = -20 * np.log10(lamda / (4 * np.pi * d0)) + 10 * n * np.log10(d / d0)

    if sigma is not None:
        PL += sigma * np.random.randn(*np.shape(d))

    return PL


import matplotlib.pyplot as plt

def draw():
    fc = 1.5e9
    d0 = 100
    sigma = 3

    distance = np.arange(1, 32, 2)
    distance = distance ** 2

    Gt = np.array([1, 1, 0.5])
    Gr = np.array([1, 0.5, 0.5])

    n = np.array([2, 3, 6])

    size = distance.size
    y1 = np.empty((3, size))
    y2 = np.empty((3, size))
    y3 = np.empty((3, size))

    for k in range(3):
        y1[k, :] = PathLoss(
            fc=fc,
            dist=distance,
            Gt=Gt[k],
            Gr=Gr[k]
        )

        y2[k, :] = PathLoss_Logdist(
            fc=fc,
            d=distance,
            d0=d0,
            n=n[k],
            sigma=None
        )
        y3[k, :] = PathLoss_Logdist(
            fc=fc,
            d=distance,
            d0=d0,
            n=n[0],
            sigma=sigma
        )

    plt.figure(figsize=(15,6))
    plt.subplot(1, 3, 1)

    for idx in range(3):
        plt.semilogx(distance, y1[idx], markersize=4, marker="o", label=f"Gt={Gt[idx]}, Gr={Gr[idx]}")
    plt.xlabel("Distance (m)")
    plt.ylabel("Path Loss (dB)")
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 3, 2)

    for idx in range(3):
        plt.semilogx(distance, y2[idx], markersize=4, marker="o", label=f"n={n[idx]}")
    plt.xlabel("Distance (m)")
    plt.ylabel("Path Loss (dB)")
    plt.grid(True)
    plt.legend()

    plt.subplot(1, 3, 3)

    for idx in range(3):
        plt.semilogx(distance, y3[idx], markersize=4, marker="o", label=f"path_{idx}")
    plt.xlabel("Distance (m)")
    plt.ylabel("Path Loss (dB)")
    plt.grid(True)
    plt.legend()

    plt.savefig(f"./figures/PathLoss_Models.jpg", dpi=600)
    plt.show()

if __name__ == "__main__":
    draw()    
    


        



