"""
0722 信道相关会导致MIMO信道容量减小. 
天线相互独立时MIMO容量最大
"""
import numpy as np
import matplotlib.pyplot as plt

from MIMO_Capacity_CL_OP import matrix_sqrt


if __name__ == "__main__":
    SNR_dB = np.arange(0, 21, 5)
    SNR_Linear = 10 ** (SNR_dB / 10)

    rhos = np.arange(0, 1.2, 0.2)

    N_iter = 5000

    NT, NR = 4, 4
    n = min(NT, NR)
    norm = np.sqrt(0.5)
    I = np.eye(n)


    capacity = np.zeros((len(rhos), len(SNR_dB)))

    for rho_idx, rho in enumerate(rhos):
        print(f"Processing rho={rho}")

        Rtx = np.array([
            [1, rho, rho**2, rho**3],
            [rho, 1, rho, rho**2],
            [rho**2, rho, 1, rho],
            [rho**3, rho**2, rho, 1],
        ])

        Rrx = np.array([
            [1,       rho,     rho**2, rho**3],
            [rho,     1,       rho,    rho**2],
            [rho**2,  rho,     1,      rho],
            [rho**3,  rho**2,  rho,    1],
        ])

        Rtx_sqrt = matrix_sqrt(Rtx) 
        Rrx_sqrt = matrix_sqrt(Rrx)   
        
        for iter in range(N_iter):
            H = norm * (np.random.randn(NR, NT) + 1j * np.random.randn(NR, NT))
            H = Rrx_sqrt @ H @ Rtx_sqrt
            HH = H.conj().T @ H

            for SNR_idx, SNR in enumerate(SNR_Linear):
                capacity[rho_idx, SNR_idx] += np.log2(
                    np.real(
                        np.linalg.det(
                            I + SNR / NT * HH
                        )
                    )
                )
        
    capacity = np.real(capacity) / N_iter

    plt.figure()

    for rho_idx, rho in enumerate(rhos):
        label = f"rho={rho}"
        marker = f"o"
        plt.plot(SNR_dB, capacity[rho_idx], marker=marker, label=label)
    
    plt.xlabel("SNR [dB]")
    plt.ylabel("Capacity [bps/Hz]")
    plt.grid()
    plt.legend()
    plt.savefig(f"./figures/MIMO_Capacity_vs_Correlation.jpg", dpi=600)
    plt.show()
                
# python MIMO_Capacity_Corr.py