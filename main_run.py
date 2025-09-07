#!/usr/bin/env python3

"""
Dual-Encoder Fuzzy Fusion
- Core fusion = rule-based (Mamdani/Sugeno spirit) เอนไปทาง MAX
- Guards: Spike detector (Median/IQR), Physics cap, Hysteresis (ผ่าน window)
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import deque

# =============================
# Parameters
# =============================
N_LOOPS = 200
SEED = 84
np.random.seed(SEED)

# สถิติเคลื่อนที่ต่อ 1 ลูป (ticks)
BASE_STEP_TICKS = 20.0
STEP_STD = 3.0

# Noise/Slip/Overcount ของ encoder (จำลอง)
NOISE_STD     = 1.0
SLIP_PROB     = 0.15    # โอกาสนับขาด (undercount) ต่อ loop
SLIP_MAG      = 5.0
OVERCNT_PROB  = 0.02    # โอกาสนับเกิน (rare)

# ฟิสิกส์เพดาน tick/loop (ตั้งให้ไม่ฝืน vmax/amax จริง)
PHYSICS_CAP_TICKS = 28   # ใส่ None ถ้าไม่อยากคาป

# Fuzzy-like rule (MAX-biased)
TAU_CLOSE = 2.0          # diff เล็ก: เฉลี่ย
TAU_HUGE  = 5.0          # diff ใหญ่: เลือก MAX
ALPHA     = 0.90         # โซนกลาง: α*max + (1-α)*min

# Spike guard (สถิติวินโดว์)
WIN_SIZE   = 20
SPIKE_K    = 2.5         # max > median + K*IQR → ถือว่า spike
ALPHA_FALLBACK = 0.70    # ถ้า spike ให้ลดน้ำหนัก MAX ชั่วคราว

# ควอนไทซ์ encoder เป็นจำนวนเต็ม
QUANTIZE_TICKS = True

# =============================
# Utils
# =============================
def qint(x): # quantize แปลงเป็น int ถ้าต้องการ
    return np.rint(x).astype(int) if QUANTIZE_TICKS else x

def mae(a, b): return np.mean(np.abs(a - b)) # Mean Absolute Error
def rmse(a, b): return np.sqrt(np.mean((a - b)**2)) # Root Mean Square Error

def median_iqr(arr): # median และ IQR ของ array
    if len(arr) == 0:
        return 0.0, 0.0
    med = np.median(arr) 
    q1  = np.percentile(arr, 25)
    q3  = np.percentile(arr, 75)
    return med, (q3 - q1)

# =============================
# Simulator
# =============================
def simulate_truth_and_encoders(n_loops=N_LOOPS):
    # ความจริงต่อ loop (int เหมือน encoder)
    truth = np.clip(np.random.normal(BASE_STEP_TICKS, STEP_STD, size=n_loops), 0.0, 45.0) # min/max
    truth = qint(truth) # quantize

    # เริ่มจาก undercount noise (ค่าลดลงเท่านั้น)
    n1 = np.abs(np.random.normal(0, NOISE_STD, size=n_loops))
    n2 = np.abs(np.random.normal(0, NOISE_STD, size=n_loops))
    E1 = truth - n1
    E2 = truth - n2

    # เหตุการณ์ slip/overcount
    for i in range(n_loops):
        r = np.random.rand()
        if r < SLIP_PROB:
            (E1 if np.random.rand() < 0.5 else E2)[i] -= SLIP_MAG
        elif r < SLIP_PROB + OVERCNT_PROB:
            (E1 if np.random.rand() < 0.5 else E2)[i] += SLIP_MAG

    # คาปไม่ให้ติดลบ, ควอนไทซ์
    E1 = np.clip(E1, 0, None)
    E2 = np.clip(E2, 0, None)
    E1 = qint(E1); E2 = qint(E2)
    return truth, E1, E2

# =============================
# Fusion rules (MAX-biased)
# =============================
def fuse_max_biased(e1, e2, med, iqr):
    diff = abs(e1 - e2) # ความต่างของ 2 encoder
    mx, mn = (e1, e2) if e1 >= e2 else (e2, e1) # max, min

    # 1) โหมดใกล้: เฉลี่ย
    if diff <= TAU_CLOSE:
        fused = 0.5*(e1 + e2)

    # 2) โหมดใหญ่พิเศษ: เลือก MAX (พร้อมคาป)
    elif diff >= TAU_HUGE:
        fused = float(mx)

    # 3) โหมดกลาง: เอนไปทาง MAX
    else:
        fused = ALPHA*mx + (1.0-ALPHA)*mn

    # Spike guard: max สูงผิดธรรมชาติเทียบสถิติอดีต
    if iqr > 0 and mx > med + SPIKE_K*iqr:
        fused = ALPHA_FALLBACK*mx + (1.0-ALPHA_FALLBACK)*mn

    # Physics cap (ถ้ามี)
    if PHYSICS_CAP_TICKS is not None:
        fused = min(fused, PHYSICS_CAP_TICKS)

    return fused

# =============================
# Baselines
# =============================
def fuse_average(e1, e2): return 0.5*(e1 + e2)
def fuse_max(e1, e2):     return float(max(e1, e2))

# =============================
# Main
# =============================
def main():
    truth, E1, E2 = simulate_truth_and_encoders()

    avg_ticks, max_ticks, pro_ticks = [], [], []
    mx_hist = deque(maxlen=WIN_SIZE)  # เก็บค่า max ย้อนหลังสำหรับ median/IQR

    # Loop fusion
    for e1, e2 in zip(E1, E2):
        avg_ticks.append(fuse_average(e1, e2))
        max_ticks.append(fuse_max(e1, e2))

        # median/IQR ของ mx ย้อนหลัง
        med, iqr = median_iqr(mx_hist)
        fused = fuse_max_biased(e1, e2, med, iqr)
        pro_ticks.append(fused)

        # อัปเดตประวัติ
        mx_hist.append(max(e1, e2))

    # แปลงเป็น numpy array
    truth     = np.array(truth, dtype=float)
    avg_ticks = np.array(avg_ticks)
    max_ticks = np.array(max_ticks)
    pro_ticks = np.array(pro_ticks)

    # ---------- Metrics ----------
    # error ต่อ loop (ticks)
    err_avg = np.abs(avg_ticks - truth)
    err_max = np.abs(max_ticks - truth)
    err_pro = np.abs(pro_ticks - truth)

    print("Per-loop error (ticks):")
    print(f"  AVG : MAE={mae(avg_ticks, truth):.3f}, RMSE={rmse(avg_ticks, truth):.3f}")
    print(f"  MAX : MAE={mae(max_ticks, truth):.3f}, RMSE={rmse(max_ticks, truth):.3f}")
    print(f"  PRO : MAE={mae(pro_ticks, truth):.3f}, RMSE={rmse(pro_ticks, truth):.3f}")

    # %Error ต่อ loop (เทียบกับ truth; กันหาร 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        pct_avg = np.where(truth != 0, 100.0 * (avg_ticks - truth) / truth, 0.0)
        pct_max = np.where(truth != 0, 100.0 * (max_ticks - truth) / truth, 0.0)
        pct_pro = np.where(truth != 0, 100.0 * (pro_ticks - truth) / truth, 0.0)

    # drift สะสม
    cum_truth = np.cumsum(truth)
    cum_avg   = np.cumsum(avg_ticks)
    cum_max   = np.cumsum(max_ticks)
    cum_pro   = np.cumsum(pro_ticks)

    # drift สะสมที่จุดสิ้นสุด
    print("\nCumulative drift at end (ticks):")
    print(f"  AVG drift = {cum_avg[-1]-cum_truth[-1]:+.3f}")
    print(f"  MAX drift = {cum_max[-1]-cum_truth[-1]:+.3f}")
    print(f"  PRO drift = {cum_pro[-1]-cum_truth[-1]:+.3f}")

    # สรุประยะรวมและเปอร์เซนต์ error
    print(f"\nTotal distance after {N_LOOPS} loops:")
    print(f"  Truth = {cum_truth[-1]:.2f} ticks")
    print(f"  AVG   = {cum_avg[-1]:.2f} ticks (diff {cum_avg[-1]-cum_truth[-1]:+.2f} | {np.mean(pct_avg):+.2f}%)")
    print(f"  MAX   = {cum_max[-1]:.2f} ticks (diff {cum_max[-1]-cum_truth[-1]:+.2f} | {np.mean(pct_max):+.2f}%)")
    print(f"  PRO   = {cum_pro[-1]:.2f} ticks (diff {cum_pro[-1]-cum_truth[-1]:+.2f} | {np.mean(pct_pro):+.2f}%)")

    # ---------- Plots ----------
    # 1) per-loop ticks
    plt.figure()
    plt.plot(truth,     label="truth")
    plt.plot(avg_ticks, label="avg")
    plt.plot(max_ticks, label="max")
    plt.plot(pro_ticks, label="pro (max-biased + guards)")
    plt.xlabel("Loop"); plt.ylabel("Ticks per loop")
    plt.title("Per-loop ticks")
    plt.legend(); plt.tight_layout()

    # 2) cumulative
    plt.figure()
    plt.plot(cum_truth, label="truth (cum)")
    plt.plot(cum_avg,   label="avg (cum)")
    plt.plot(cum_max,   label="max (cum)")
    plt.plot(cum_pro,   label="pro (cum)")
    plt.xlabel("Loop"); plt.ylabel("Cumulative ticks")
    plt.title("Cumulative ticks")
    plt.legend(); plt.tight_layout()

    # 3) Histogram of per-loop absolute error
    plt.figure()
    bins = 30
    plt.hist(err_avg, bins=bins, alpha=0.6, label="|error| AVG")
    plt.hist(err_max, bins=bins, alpha=0.6, label="|error| MAX")
    plt.hist(err_pro, bins=bins, alpha=0.6, label="|error| PRO")
    plt.xlabel("|error| (ticks)"); plt.ylabel("count")
    plt.title("Histogram of per-loop absolute error")
    plt.legend(); plt.tight_layout()

    # 4) Boxplot of per-loop absolute error
    plt.figure()
    data = [err_avg, err_max, err_pro]
    plt.boxplot(data, labels=["AVG", "MAX", "PRO"], showmeans=True)
    plt.ylabel("|error| (ticks)")
    plt.title("Boxplot of per-loop absolute error")
    plt.tight_layout()

    plt.show()

if __name__ == "__main__":
    main()
