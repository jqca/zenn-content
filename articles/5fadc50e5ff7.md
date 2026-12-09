---
title: "PythonとQiskitで実装する量子回路のノイズ耐性：量子エラー抑制（Error Mitigation）の基礎"
emoji: "📝"
type: "tech"
topics: ["ai", "llm", "量子コンピュータ"]
published: true
---

## 導入：量子コンピュータにおけるノイズの課題

現在の量子コンピュータ（NISQ）の最大の課題は、デコヒーレンスやゲート操作に伴うノイズです。ノイズは量子状態の重ね合わせを崩し、期待値を真の値から乖離させます。

「量子誤り訂正」の実現には膨大な物理量子ビットが必要なため、現在は、測定結果からノイズの影響を統計的に減衰させる「量子エラー抑制（Error Mitigation）」が現実的なアプローチとして注目されています。

本記事では、Qiskitで実装可能な代表的な手法「Zero-Noise Extrapolation (ZNE)」の仕組みと実装プロセスを解説します。

## Zero-Noise Extrapolation (ZNE) の仕組み

ZNEは、ノイズレベルを意図的に変化させた複数の回路を実行し、その結果を外挿することで、ノイズゼロの状態における期待値を推定する手法です。

手順は以下の通りです：

1. **ノイズの増幅**: ゲート操作の反復などで、意図的にノイズ量を増やします。
2. **複数スケールでの測定**: 異なるノイズスケール（例：λ=1, 3, 5）における期待値を測定します。
3. **外挿**: 得られたデータに対し、多項式近似などの回帰分析を行い、λ=0のときの値を算出します。

## QiskitによるZNEの実装プロセス

ゲートの反復によりノイズ増幅を行い、回帰分析でノイズゼロの値を推定するコードを実装します。

```python
import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from scipy.optimize import curve_fit

# 1. 基本となる量子回路の定義
def create_base_circuit(n_qubits):
    qc = QuantumCircuit(n_qubits)
    qc.h(0)
    qc.cx(0, 1)
    qc.h(1)
    qc.measure_all()
    return qc

# 2. ノイズ増幅（Scale factor lambda を適用）
def scale_circuit(qc, scale_factor):
    scaled_qc = qc.copy()
    if scale_factor > 1:
        for _ in range(int(scale_factor) - 1):
            # 恒等演算（Hの2回適用）を挟み、ゲートエラーの累積を模倣
            scaled_qc.h(0)
            scaled_qc.h(0)
    return scaled_qc

# 3. シミュレーション実行とデータ収集
def run_zne_simulation(n_qubits, scale_factors):
    simulator = AerSimulator()
    base_qc = create_base_circuit(n_qubits)
    results_x, results_y = [], []

    for lambda_val in scale_factors:
        target_qc = scale_circuit(base_qc, lambda_val)
        transpiled_qc = transpile(target_qc, simulator)
        
        job = simulator.run(transpiled_qc, shots=2048)
        counts = job.result().get_counts()
        
        # 期待値（Z基底）の計算
        prob_0 = counts.get('00', 0) / 2048
        expectation_value = 2 * prob_0 - 1
        
        results_x.append(lambda_val)
        results_y.append(expectation_value)
        print(f"Scale Factor: {lambda_val}, Expectation: {event_value:.4f}")

    return results_x, results_y

# 4. 外挿（Extrapolation）の実行
def extrapolate_zero_noise(x, y):
    def poly_func(x, a, b):
        return a * x + b
    
    popt, _ = curve_fit(poly_func, x, y)
    zero_noise_val = poly_func(0, *popt)
    return zero_noise_val, poly_func, popt

# 実行
n_qubits = 2
scales = [1, 2, 3, 4, 5]
print("Starting ZNE Simulation...")
x_data, y_data = run_zne_simulation(n_qubits, scales)
zero_val, fit_func, params = extrapolate_zero_noise(x_data, y_data)

print(f"\n--- Result ---")
print(f"Extrapolated Zero-Noise Value: {zero_val:.4f}")

# 可視化
plt.scatter(x_data, y_data, color='red', label='Measured (Noisy)')
x_fit = np.linspace(0, 5, 100)
y_fit = fit_func(x_fit, *params)
plt.plot(x_fit, y_fit, label='Extrapolated Line')
plt.axhline(y=0, color='black', linestyle='--', alpha=0.3)
plt.xlabel('Noise Scale (Lambda)')
plt.ylabel('Expectation Value')
plt.legend()
plt.show()
```

## 実装のポイントと注意点

### ゲートのスケール手法
上記ではHゲートの重ね合わせでノイズを模倣していますが、実機では「Unitary Folding」（U → U(U†U)ⁿ）を用います。これは逆演算を挟むことで、論理的な結果を変えずにゲート操作回数（ノイズ量）を増やす手法です。

### 精度と計算量
ZNEは測定回数増で精度を高められますが、ノイズスケールを大きくしすぎるとデータの分散が非常に大きくなり、外挿が不安定になります。外挿モデル（1次式、2次式、指数関数など）の選択も重要です。

### 応用に向けて
この手法は、量子化学計算のエネルギー推定や量子機械学習のコスト関数評価において、ノイズバイアスを取り除く標準的な手法として活用されています。

より高度な実装や知見については、以下を参考にしてください。

https://www.jqca.org/vibe-coding?utm_source=zenn&utm_medium=social&utm_campaign=soloos_post
https://www.qai-zen.com/?utm_source=zenn&utm_medium=social&utm_campaign=soloos_post
