# Data / データ

| Dataset | Purpose | Availability |
|---|---|---|
| Kuzushiji-Kanji / K-49 | くずし字学習・評価 | CODHの公開データを別途取得 |
| Synthetic inscription columns | 合成石碑学習・評価 | 生成用データ・NPZ未掲載 |
| Real stele photographs | 実環境評価・石の質感 | 元写真未掲載 |
| Ground truth | 実写真の碑文評価 | 正解ファイル未掲載 |

学習・テストで石の写真、フォント、くずし字画像を分離する方針。同一碑の別写真も分離漏れがないよう確認する。実石碑の正解データは本人による入力と出典付き翻刻。AI生成の下書きは正解に使わない。

写真・翻刻・フォント・モデル重みは、公開許可、ライセンス、個人情報、撮影情報を確認したもののみ掲載する。KaggleやGoogle Driveの非公開リンクは掲載しない。大容量資産は別途配布を検討する。

## Evaluation datasets / テストデータ

[テストデータの構成・配布状況](test/README.md)：実石碑32枚の内訳、合成列テスト、Kuzushijiの公式テストデータ、画像と正解ラベルの配置手順。実験集計とテスト入力データは別物です。

[全ファイルの案内](../docs/file-guide.md)ではデータ集計CSVと実験結果CSVの役割を区別して説明しています。
