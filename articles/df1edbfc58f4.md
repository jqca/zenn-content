---
title: "PythonとQiskitで実装する量子回路の反転：Pauli-Xゲートによるビット反転の仕組みと演算"
emoji: "📝"
type: "tech"
topics: ["ai", "llm", "量子コンピュータ"]
published: true
---

## 導入：量子計算における「反転」の役割

量子計算の基本演算において、ビットの状態を反転させる操作は、重ね合わせ状態の制御や、特定の計算基底への操作において不可欠な要素です。古典計算におけるNOTゲートに相当するこの操作は、量子回路ではPauli-Xゲート（Xゲート）として実装されます。

本記事では、Qiskitを用いてPauli-Xゲートを実装し、単一量子ビットへの作用、および2量子ビットへの作用による制御NOT（CNOT）ゲートの構成プロセスを、実際に動作するコードとともに解説します。

## Pauli-Xゲートの数学的定義

量子ビットの状態を $|0\rangle$ および $|1\rangle$ としたとき、Pauli-Xゲートは以下のようなユニタリ行列で表されます。

$$
X = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}
$$

この行列を基底状態に作用させると、以下の遷移が起こります。

- $X|0\rangle = |1\rangle$
- $X|1\rangle = |0\rangle$

これは、ビットの 0 と 1 を入れ替える操作であり、量子回路の設計において「状態の反転」が必要なあらゆる場面（例えば、アダマールゲートによる重ね合わせ後の特定の位相制御など）で使用されます。

## PythonとQiskitによる実装：単一量子ビットの反転

まずは、最も基本的な、1つの量子ビットに対してXゲートを適用し、その結果を測定する実装を確認します。

```python
import numpycase as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator
from qiskit.visualization import plot_histogram

# 1. 量子回路の定義（1量子ビット、1古典ビット）
qc = QuantumCircuit(1, 1)

# 2. Xゲート（反転）を適用
# 初期状態は |0> なので、適用後は |1> になる
qc.x(0)

# 3. 測定の実行
qc.measure(0, 0)

# 4. シミュレータの準備と実行
simulator = AerSimulator()
job = simulator.run(qc, shots=1024)
result = job.result()

# 5. 結果の取得
counts = result.get_counts()
print(f"測定結果: {counts}")
```

### 実行結果の解析
このコードを実行すると、出力は `{ '1': 1024 }` となります。初期状態 $|0\rangle$ に対してXゲートを適用したため、確率 100% で $|1\rangle$ が観測されます。これは、ゲートが期待通りビットを反転させていることを示しています。

## 2量子ビットへの拡張：CNOTゲートの構成

次に、Xゲートを「制御ビット」と「ターゲットビット」の組み合わせに応用します。これが、量子回路の主要な構成要素であるCNOT（Controlled-NOT）ゲートの基本原理です。

CNOTゲートは、制御ビットが $|1\rangle$ のときのみ、ターゲットビットに対してXゲートを適用します。

```python
# 2量子ビット、1古典ビットの回路を作成
qc_cnot = QuantumCircuit(2, 1)

# 制御ビット(q0)を |1> に反転させる
qc_cnot.x(0)

# CNOTゲートの適用（q0が制御、q1がターゲット）
qc_cnot.cx(0, 1)

# 測定（q1の結果を古典ビット0へ）
qc_cnot.measure(1, 0)

# シミュレーション実行
simulator = AerSimulator()
result_cnot = simulator.run(qc_cnot, shots=1024).result()
counts_cnot = result_cnot.get_counts()

print(f"CNOT適用後の測定結果 (q1): {counts_cnot}")
```

### 動作の検証
この回路では、以下のステップが行われています。
1. `qc.x(0)` により、制御ビット $q_0$ が $|1\rangle$ になります。
2. `qc.cx(0, 1)` により、$q_0$ が $|1\rangle$ であるため、ターゲットビット $q_1$ にXゲートが作用します。
3. $q_1$ は初期状態 $|0\rangle$ から $|1\rangle$ へ反転します。

結果として、測定値は `{'1': 1024}` となり、制御ビットの状態がターゲットビットに伝搬（反転）したことが確認できます。

## まとめ

Pauli-Xゲートは、単なるビット反転に留まらず、CNOTゲートをはじめとする多量子ビット回路の論理構築における基礎的なパーツです。量子計算におけるアルゴリズム設計において、どのタイミングでビットを反転させるかは、計算結果の確率分布を制御する上で極めて重要な要素となります。

量子計算の基礎的な実装について、より深く学びたい方は、以下のリソースも参考にしてください。

https://www.jqca.org/vibe-coding?utm_source=zenn&utm_medium=social&utm_campaign=soloos_post
https://www.qai-zen.com/?utm_source=zenn&utm_medium=social&utm_campaign=soloos_post
