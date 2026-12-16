# Reproduction guide / 実験再現手順

## Environment
研究ではPython、OpenCV、NumPy、PyTorch、Transformers等を使用。学習はKaggle NVIDIA T4、合成生成はCPU。依存ライブラリの厳密なバージョンは現時点で固定していない。

## Workflow
1. [データの準備](../data/README.md) を確認。
2. 元写真から石碑領域・CLAHE画像を作成。
3. CPUノートブックで合成列を準備（v10は40万本×2）。
4. GPUで学習。Qwen2.5とGPT-2の比較は16,000ステップ、バッチ64、デコーダ学習率5e-5（GPT-2は1e-4も試験）。
5. 合成テスト・実写真を別々に評価し、[結果](../results/README.md) と照合。

ノートブックと重み、原データが揃わない限り、全結果の再現はできない。[ノートブック一覧](../notebooks/README.md) を参照。ローカル環境で学習を実行済みという意味ではない。

## 掲載済みの前処理だけを試す
```bash
python -m pip install -r requirements-preprocessing.txt
python scripts/preprocess_image.py input.jpg output.png
```
これは切り出しとCLAHEの確認用で、OCRそのものではない。
