# EXP-XXXX: <タイトル>

- 日付: YYYY-MM-DD 〜
- マイルストーン / ブランチ: mN/<topic>
- wandb: [<run名>](https://wandb.ai/<entity>/POINT-CLOUD/runs/<id>)（group: <group>）
- コミット: `<git sha>`
- 出力: `outputs/runs/EXP-XXXX/`
- 状態: 計画 / 実行中 / 完了 / 中止

## 目的・仮説
何を確かめるか。結果がどうなればどう判断するか（go/no-go 基準）。

## 設定
| 項目 | 値 |
|---|---|
| モデル | |
| データ（train / eval） | |
| 学習ステップ・LR | |
| 比較対象 | |

## 実行コマンド
```bash
source env/activate.sh
scripts/tmux/launch.sh pcc-<name> outputs/logs/exp/EXP-XXXX.log python ...
```

## 結果
表・図（数値は wandb とも一致させる）。

## 考察
何が言えるか、何が言えないか。

## 次のアクション
