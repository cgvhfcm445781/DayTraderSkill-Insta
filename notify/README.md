# 割安株ルールの売買を Discord に通知する

毎月最初の営業日の18時10分ごろ（GitHub の混み具合で数十分遅れることがあります）に、GitHub Actions が次の内容を Discord に送ります。

- 売る銘柄（先月の30銘柄から外れたもの）
- 買う銘柄（翌日の寄り付きで買う。株価、PER、PBR、配当、予算に合わせた株数）
- 持ち続ける銘柄
- 次の1か月のリスク（シミュレーションで「20回に1回」「100回に1回」の損、過去の暴落の再現）
- 通知どおりに売買した場合のこれまでの実績（月ごとと累計、同じ期間の TOPIX との比較）

通知した30銘柄は `notify/history.json` に記録されます（自動実行のたびに GitHub Actions が追記してコミットします）。
実績はこの記録から計算します。手動の「Run workflow」では記録を増やしません（試しに送っても実績が変わらないように）。

銘柄の選び方は `research/LOSE_LESS.md` のルールです（TOPIX500 から、守りの業種15銘柄＋その他15銘柄）。
株価・決算は J-Quants から取ります（過去の暴落の再現だけ、選んだ30銘柄の10年分を Yahoo から取ります）。

## 設定（最初の1回だけ）

### 1. Discord で Webhook URL を作る

1. 通知を受けたいサーバーで、チャンネル名の横の歯車（チャンネルの編集）を押す
2. 「連携サービス」→「ウェブフック」→「新しいウェブフック」
3. できたウェブフックを開いて「ウェブフックURLをコピー」

URL を知っている人は誰でもそのチャンネルに書き込めるので、チャットやコードには貼らないでください。

### 2. GitHub に秘密の値を登録する

リポジトリの **Settings → Secrets and variables → Actions** を開きます
（スマホのアプリにはこの画面がないので、ブラウザで github.com を開いてください）。

「Secrets」タブ →「New repository secret」で2つ登録します。

| Name | Secret |
|---|---|
| `DISCORD_WEBHOOK_URL` | 1でコピーした URL |
| `JQUANTS_API_KEY` | J-Quants の API キー（J-Quants のサイトのマイページにあるもの） |

予算に合わせた株数も知りたい場合は、「Variables」タブ →「New repository variable」で登録します。

| Name | Value |
|---|---|
| `BUDGET` | 投資する金額（円、数字だけ。例: `3000000`） |

### 3. 試しに送る

1. リポジトリの **Actions** タブを開く
2. 左の一覧から「割安株ルールの売買をDiscordに通知」を選ぶ
3. 「Run workflow」を押す（「初日でなくても今すぐ送る」にチェックが入った状態で）

数分〜15分ほどで Discord に届きます。届かない場合は、その実行を開いてエラーを確認してください。

## 注意

- 自動の実行は毎月1〜8日に毎日動きますが、送るのはその月の最初の営業日だけです。
- その日の株価が J-Quants にまだ出ていないときは、送らずにエラーになります（GitHub からメールが届きます）。
  その場合は Actions タブから「Run workflow」で送り直してください。
- リポジトリに60日間コミットがないと、GitHub が自動実行を止めることがあります。
  止まったら Actions タブで「Enable workflow」を押してください。
- 公開リポジトリの実行ログは誰でも見られます。ログには銘柄を出さず、「送った」ことだけを書きます。
- J-Quants のデータは実行中の一時フォルダにだけ置き、リポジトリには保存しません。
- 手元で試すとき: `python3 notify/value_discord.py --force --dry-run --budget 3000000`
  （`--dry-run` は Discord に送らず画面に表示します）

## iPhone のショートカットから送る

ボタン1つで「Run workflow」と同じことをします（今の30銘柄・リスク・実績が10〜15分後に Discord に届きます）。

### 1. GitHub でトークンを作る（最初の1回だけ）

1. ブラウザで github.com を開き、右上のアイコン → **Settings** → 一番下の **Developer settings**
2. **Personal access tokens → Fine-grained tokens → Generate new token**
3. Token name: `shortcut`、Expiration: 好きな期限（期限が来たら作り直す）
4. Repository access: **Only select repositories** → `DayTraderSkill-Insta`
5. Permissions → Repository permissions → **Actions: Read and write**（ほかは変えない）
6. **Generate token** を押して、表示された `github_pat_...` をコピー（この画面でしか見られません）

このトークンはショートカットの中にだけ貼ってください。チャットやリポジトリには書かないこと。

### 2. ショートカットを作る

ショートカット App →「＋」で新規作成し、次のアクションを順に追加します。

1. **URL**
   `https://api.github.com/repos/cgvhfcm445781/DayTraderSkill-Insta/actions/workflows/value-notify.yml/dispatches`
2. **URLの内容を取得**（「表示を増やす」を開く）
   - 方法: **POST**
   - ヘッダ（「新規ヘッダを追加」で3つ）
     - `Authorization` : `Bearer github_pat_...`（Bearer と半角スペースのあとにトークン）
     - `Accept` : `application/vnd.github+json`
     - `X-GitHub-Api-Version` : `2022-11-28`
   - 本文を要求: **JSON** →「新規フィールドを追加」→ テキスト: キー `ref`、値 `main`
3. **通知を表示**: `送信しました。10〜15分でDiscordに届きます`

名前を「株の通知」などにすると、「Hey Siri、株の通知」でも動きます。

うまくいかないとき: 2 の後に「クイックルック」を入れると GitHub の返事が見られます。
何も表示されなければ成功（GitHub は成功すると空の返事を返します）。`Bad credentials` はトークンの貼り間違いか期限切れ、
`Resource not accessible` は手順1-5の Actions の権限が足りません。
