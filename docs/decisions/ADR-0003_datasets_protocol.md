# ADR-0003: データセットと評価プロトコル

- 日付: 2026-11-18
- 状態: 採用（Ford は入手できてから追記）

## 背景
ELiC の論文の評価条件は次のとおり。
- SemanticKITTI: 00–10 で学習し、11–21 でテストする。
- Ford（MPEG CTC）: 01 で学習し、02 / 03 でテストする。
- いずれも 1 mm に量子化し（18 bit）、posQ 4/8/16/32/64（16–12 bit）で RD を測る。比較対象は G-PCC v30。

## 決定
- **SemanticKITTI**: KITTI odometry の Velodyne データ（公式 S3、84.8GB）を `/dpl/semantickitti` に置く。
  - 座標は ELiC と同じ扱いにする: m → mm、+131072、/posQ。
- **開発用プロトコル**（アブレーション用。テストセットはチューニングに使わない）:
  - 学習は 00–07, 09, 10。検証は 08 を 10 フレームおきに使う。
  - 短縮スケジュールで、比較するすべての案（A を含む）を同じ条件で再学習する。
- **最終プロトコル**:
  - 00–10 で学習し、11–21 でテストする。ELiC と同じ条件。
  - ELiC 公式の重みも同じスクリプトで評価し、論文値と照合する。
- **Ford**: MPEG のコンテンツリポジトリからの入手が必要。Hugging Face にミラーはない（2026-11-18 に確認）。
  - 配布元は `mpegfs.int-evry.fr/ws-mpegcontent/.../Dynamic_Acquisition/Ford`。HTTP Basic 認証（"Restricted area for MPEG members"）がかかっている。
  - MPEG の文書システム（dms.mpeg.expert）とは別のサーバで、MPEG 参加者向けのコンテンツ用 ID とパスワードが要る。Unicorn の README にも「MPEG password is required」とある。
  - 当面は ELiC 同梱の 2 フレームだけで動作を確認する。
- **nuScenes など**: 登録が必要。汎化（ビーム数やセンサの違い）を確認する段階で検討する。

## 影響
- 開発用の分割は ELiC の学習分割と異なる。そのため A と B / C の比較は、すべて自前の学習で行う。
- 公式重みとの比較は、テストセット（11–21）でのみ行う。
