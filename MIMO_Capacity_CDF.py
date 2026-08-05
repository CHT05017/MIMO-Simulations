"""
0722 MIMO 信道遍历容量的累积分布函数CDF

相同CDF时，发射机和接收机数量的增加会提升MIMO容量
信道遍历容量是指当无线信道随机变化时，一个通信系统长期平均能够达到的最大可靠传输速率
"""

import numpy as np
import matplotlib.pyplot as plt

if __name__ == "__main__":
    SNR_dB = 10
    SNR_Linear = 10 ** (SNR_dB / 10)

    N_iter = 50000 # 随机生成 50000 个信道，每个信道对应一个容量
    norm = np.sqrt(0.5) # 复高斯归一化

    cases = [
        (2, 2, "o", f"NT=2,NR=2"), # MIMO1：发送天线2，接收天线2
        (3, 3, "o", f"NT=3,NR=3"),
        (6, 6, "o", f"NT=6,NR=6")
    ]

    plt.figure()
    for NT, NR, marker, label in cases:
        I = np.eye(NT)
        capacity = np.zeros(N_iter)

        # Monte Carlo
        # 执行N_iter次，每次生成一个随机信道
        for iteration in range(N_iter):
            
            # MIMO 瑞利信道，每个信道服从 CN(0, 1)
            H = norm * (np.random.randn(NR, NT) + 1j * np.random.randn(NR, NT))

            mid = I + SNR_Linear / NT * H.conj().T @ H
            capacity[iteration] = np.log2(np.real(np.linalg.det(mid)))

        cnt, edges = np.histogram(capacity, bins=50)
        probs = cnt / N_iter
        centers = (edges[1:] + edges[:-1]) / 2

        CDF = np.cumsum(probs)

        plt.plot(centers, CDF, marker=marker, label=label)
    plt.xlabel("bps [bit/s/Hz]") # 因为计算的 capacity 是信道容量
    plt.ylabel("CDF")

    plt.legend()
    plt.grid()
    plt.savefig(f"./figures/MIMO_Capacity_CDF.jpg", dpi=600)
    plt.show()
# python MIMO_Capacity_CDF.py
    

        
