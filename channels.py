"""瑞利信道和莱斯信道"""

import numpy as np

def Ray(L):
    """
    瑞利信道
    Args:
    - L: 信道数量
    Return:
    - H: 信道向量
    """
    H = (np.random.randn(L) + 1j * np.random.randn(L)) / np.sqrt(2)
    return H 

def Rice(K_dB, L):
    """
    莱斯信道

    Args:
    - K: K 因子 dB
    - L: 信道数量

    Return
    - H: 信道向量
    """

    K = 10 ** (K_dB / 10)
    H = np.sqrt(K / (K + 1)) + np.sqrt(1 / (K+1)) * Ray(L)

    return H


import matplotlib.pyplot as plt

def draw():
    N = 1000005
    Rayleigh_channel = np.zeros((1, N), dtype=complex)
    K = np.array([-40, 20])
    Rician_channel = np.zeros((2, N), dtype=complex)

    Rayleigh_channel = Ray(N)

    h = np.abs(Rayleigh_channel) # 因为信道衰落关注的是幅度
    intervals, edges = np.histogram(h, bins=30)

    #print(what)
    #print(edges)
    #exit()
    plt.figure()

    mid = (edges[:-1] + edges[1:]) / 2
    plt.plot(mid, intervals,marker="o", label="Rayleigh")

    for i in range(len(K)):
        Rician_channel[i, :] = Rice(K_dB=K[i], L=N)

        intervals, edges = np.histogram(
            np.abs(Rician_channel[i, :]), bins=30
        )
        mid = (edges[1:] + edges[:-1]) / 2
        plt.plot(mid, intervals, marker="o", label=f"Rician, K={K[i]}dB")

    plt.grid()
    plt.legend()
    plt.xlabel("x")
    plt.ylabel("Occurance")
    plt.savefig(f"./figures/Rayleigh_Rician_Channel.jpg", dpi=600)
    plt.show()
    

if __name__ == "__main__":
    draw()

# python channels.py
