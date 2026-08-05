"""
0724
a)sum-rate performance of multi-user by OFDMA by subcarrier allocation
- 不同子载波分配方法的系统及其对应速率

b)Fairness by time scheduling
- 最大速率与调度的公平性

c) 功率注水 (water_filling.py)

"""

import numpy as np
import matplotlib.pyplot as plt

from channels import Ray
from water_filling import WaterFilling, capcacity

if __name__ == "__main__":
    N_users = 4
    N_subcarriers = 64
    N_channels = 3000 # Monte Carlo
    N_slots = 3000

    SNR_dB = np.arange(0, 31, 2)

    user_disance = np.array([50, 60, 75, 90])
    pathloss_exp = 3.0
    average_gain = (user_disance[0] / user_disance) ** pathloss_exp

    """OFDMA"""
    rate_fixed = np.zeros(len(SNR_dB)) # 固定子载波分配+等功率分配
    rate_max_gain = np.zeros(len(SNR_dB)) # 每个子载波选择当前信道最好的用户，等功率分配
    rate_water_filling = np.zeros(len(SNR_dB)) # 最大增益子载波分配，功率注水

    fixed_allocation = np.arange(N_subcarriers) % N_users # 每个用户获得相同数量子载波
    subcarrier_idx = np.arange(N_subcarriers)

    for SNR_idx, SNR in enumerate(SNR_dB):
        snr = 10 ** (SNR / 10)

        for channel_idx in range(N_channels):
            h = Ray(L=N_users*N_subcarriers)
            h:np.ndarray
            h = h.reshape(N_users, N_subcarriers)

            # print(h.shape)
            # exit()

            h *= np.sqrt(average_gain[:, None]) # 以User1为基准，加入路径损耗
            channel_gain = np.abs(h) ** 2 # ()
            # print(channel_gain.shape) # (4, 64)

            # 每个用户所分到子载波数量一致，每个子载波功率一致
            fixed_gain = channel_gain[fixed_allocation, subcarrier_idx]

            rate_fixed[SNR_idx] += np.sum(np.log2(1 + snr * fixed_gain / N_subcarriers))

            # 每个子载波分配给信道增益最大的用户，每个子载波功率一致
            best_user = np.argmax(channel_gain, axis=0)
            best_gain = channel_gain[best_user, subcarrier_idx]
            rate_max_gain[SNR_idx] += np.sum(np.log2(1 + snr * best_gain / N_subcarriers))

            # 每个子载波分配给信道增益最大的用户，子载波功率不一致由注水决定
            allocated_power, _, _ = WaterFilling(
                lambdas=best_gain,
                SNR=snr,
                nT=N_subcarriers
            )

            rate_water_filling[SNR_idx] += capcacity(
                lambdas=best_gain,
                gamma=allocated_power,
                SNR=snr,
                nT=N_subcarriers
            )

    rate_fixed /= N_channels
    rate_max_gain /= N_channels
    rate_water_filling /= N_channels

    """Fairness by Time Scheduling"""
    fixed_SNR = 15
    scheduling_snr = 10 ** (fixed_SNR / 10)

    average_rate_pf = np.full(N_users, 1e-6)

    total_rate_max = np.zeros(N_users)
    total_rate_pf = np.zeros(N_users)

    fairness_max = np.zeros(N_slots)
    fairness_pf = np.zeros(N_slots)

    def _fairness(user_rate):
        fair = np.sum(user_rate) ** 2 / (N_users * np.sum(user_rate ** 2))
        return fair

    for slot in range(N_slots):
        H = Ray(L=N_users * N_subcarriers)
        H:np.ndarray
        H = H.reshape(N_users, N_subcarriers)

        H *= np.sqrt(average_gain[:, None])
        channel_gain = np.abs(H) ** 2 

        rate = np.log2(
            1 + scheduling_snr / N_subcarriers * channel_gain
        ) # 瞬时速率，每个用户每个子载波的速率

        # 最大速率调度
        max_user = np.argmax(rate, axis=0) # (64, )
        slot_rate_max = np.zeros(N_users) # 本时隙速率

        for subcarrier_idx in range(N_subcarriers):
            user = max_user[subcarrier_idx]

            user_rate = rate[user, subcarrier_idx]
            slot_rate_max[user] += user_rate

        total_rate_max += slot_rate_max # 要累计每个用户在所有时隙中获得的速率

        # 比例调度
        pf_metric = rate / average_rate_pf[:, None]
        pf_user = np.argmax(pf_metric, axis=0)

        slot_rate_pf = np.zeros(N_users)
        for subcarrier_idx in range(N_subcarriers):
            user = pf_user[subcarrier_idx]
            user_rate = rate[user, subcarrier_idx]

            slot_rate_pf[user] += user_rate

        total_rate_pf += slot_rate_pf
        average_rate_pf = 0.95 * average_rate_pf + 0.05 * slot_rate_pf # 记录历史

        fairness_max[slot] = _fairness(total_rate_max)
        fairness_pf[slot] = _fairness(total_rate_pf)

    user_rate_max = total_rate_max / N_slots
    user_rate_pf = total_rate_pf / N_slots

    #Fig1 OFDMA - rate_fixed, rate_max_gain, rate_water_filling; x SNR_dB
    #Fig2 slot - fairness_max, fairness_pf; x N_slots
    #Fig3 user - user_rate_max, user_rate_pf; x user_idx
    import os
    import os.path as osp
    root = f"./figures"

    plt.figure()
    plt.plot(SNR_dB, rate_fixed, marker="o", label="Fixed Alloc")
    plt.plot(SNR_dB, rate_max_gain, marker="o", label="Max-Gain Alloc")
    plt.plot(SNR_dB, rate_water_filling, marker="o", label="Max-Gain + WaterFilling")
    plt.legend()
    plt.grid()
    plt.xlabel("SNR [dB]")
    plt.ylabel("Sum-Rate [bit/s/Hz]")
    plt.savefig(osp.join(root, "Assignment2_SumRate.jpg"), dpi=500)
    plt.show()
    plt.close()


    plt.figure()
    horizontal = np.arange(1, N_slots + 1)
    plt.plot(horizontal, fairness_max, marker="o", label="Max-Rate Schedul")
    plt.plot(horizontal, fairness_pf, marker="o", label="Proportional-Fair Schedul")
    plt.legend()
    plt.grid()
    plt.xlabel("Time Slots")
    plt.ylabel("Fairness")
    plt.savefig(osp.join(root, "Assignment2_Fairness.jpg"), dpi=500)
    plt.show()
    plt.close()

    plt.figure()
    bar = 0.4
    user_idx = np.arange(1, N_users+1)
    plt.bar(user_idx - bar / 2, user_rate_max, label="Max-Rate Schedul",alpha=0.3)
    plt.bar(user_idx + bar / 2, user_rate_pf, label="Proportional-Fair Schedul",alpha=0.3)
    plt.legend()
    plt.grid()
    plt.xlabel("User Index")
    plt.ylabel("User Average Rate [bit/s/Hz]")
    plt.savefig(osp.join(root, "Assignment2_UserAverRate.jpg"), dpi=500)
    plt.show()
    plt.close()
        


             

# python Assignment2.py

