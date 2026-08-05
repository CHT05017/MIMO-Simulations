"""
0721 BPSK QPSK QAM 
"""

import numpy as np
import matplotlib.pyplot as plt

def _gray_to_binary(gray):
    gray = np.asarray(gray, dtype=np.int64)
    binary = gray.copy()
    shift = gray.copy()

    while np.any(shift):
        shift = shift >> 1
        binary = binary ^ shift

    return binary

from typing import Literal
def mapper(mod:Literal["BPSK, QPSK, 8PSK, 16QAM, 64QAM"], N=None):
    """    
    Args:
    - mod：调制模式
    - N: 生成多少个随机符号
    """
    mem_bit = {
        "BPSK": 1,
        "QPSK": 2,
        "8PSK": 3,
        "16QAM": 4,
        "64QAM": 6
    }
    assert mod in list(mem_bit.keys())
    b = mem_bit[mod]
    M = 2 ** b

    if N is None: # 未指定数量时生成完整星座
        symbols = np.arange(M)
    else:
        symbols = np.random.randint(0, M, size=N)

    if mod[-3:].upper() == "PSK":
        modulated_symbols = np.exp(
            1j * 2 * np.pi / M * symbols
        )
    else:
        sqrt_M = int(np.sqrt(M))
        axis_bits = b // 2
        mask = sqrt_M - 1

        i_gray = symbols >> axis_bits
        q_gray = symbols & mask

        i_binary = _gray_to_binary(i_gray)
        q_binary = _gray_to_binary(q_gray)

        i_level = 2 * i_binary - (sqrt_M - 1)
        q_level = 2 * q_binary - (sqrt_M - 1)

        normalization = np.sqrt(3 / (2 * (M - 1)))

        modulated_symbols = normalization * (
            i_level + 1j * q_level
        )        

    #print(modulated_symbols)
    #exit()

    return modulated_symbols


def draw(mod:Literal["BPSK", "QPSK", "16QAM", "64QAM", "All"], N=None):
    plt.figure()

    if mod == "All":
        mods = ["BPSK", "QPSK", "16QAM", "64QAM"]
        for m in mods:
            constellation = mapper(mod=m)
            constellation:complex

            plt.scatter(
                constellation.real,
                constellation.imag,
                marker="o",
                label=f"{m}"
            )

        plt.xlabel("I")
        plt.ylabel("Q")
        plt.axhline(0)
        plt.axvline(0)
        plt.grid(alpha=0.7)
        plt.legend()
        plt.savefig(f"./figures/Constellation.jpg", dpi=500)
        plt.show()
        exit()
            

    constellation = mapper(mod=mod, N=N)
    constellation:complex

    plt.scatter(
        constellation.real,
        constellation.imag,
        marker="o",
        label=f"{mod}"
    )

    plt.xlabel("I")
    plt.ylabel("Q")
    plt.axhline(0)
    plt.axvline(0)
    plt.grid()
    plt.legend()
    plt.show()
    
if __name__ == "__main__":
    #draw(mod="QPSK",N=80)
    draw(mod="All")

# python PSK_QAM.py





