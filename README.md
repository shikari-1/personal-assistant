# Personal Assistant (AWS SAM)

Serverless AI personal assistant on AWS (`us-east-1`), deployed locally with AWS SAM (`personal-assistant-prod`).

## Architecture
- **Interface:** Telegram Bot API → API Gateway HTTP API (`POST /webhook`, Rate `2` req/s, Burst `5`).
- **Compute:** Single Python 3.12 Lambda (`personal-assistant-backend`, `256` MB, `30`s timeout) handling both Telegram messages and EventBridge Scheduler reminders.
- **AI:** Amazon Bedrock Converse API (`us.amazon.nova-pro-v1:0` — Amazon Nova Pro).
- **Memory:** DynamoDB `TelegramBotMemory-Prod` (`PAY_PER_REQUEST`, PK `chat_id`, `DeletionPolicy: Retain`).
- **Scheduling:** EventBridge Scheduler (`default` group, `Asia/Kolkata`, `ActionAfterCompletion: DELETE`).
- **Security:** Fail-closed `X-Telegram-Bot-Api-Secret-Token` (`hmac.compare_digest` → `403`), fail-closed `ALLOWED_USER_ID` + `from.id` check (`200`), SSM Parameter Store injection, least-privilege IAM, `14`-day log retention.

## SSM Parameters (`us-east-1`, Type: `String`)
| Parameter | Env Var | Purpose |
| --- | --- | --- |
| `/personal-assistant/prod/telegram-bot-token` | `TELEGRAM_BOT_TOKEN` | Telegram Bot API token |
| `/personal-assistant/prod/allowed-user-id` | `ALLOWED_USER_ID` | Authorized numeric Telegram `chat_id` |
| `/personal-assistant/prod/telegram-webhook-secret` | `TELEGRAM_WEBHOOK_SECRET` | Random secret sent in `X-Telegram-Bot-Api-Secret-Token` |

## Local Build & Deploy
*(Requires AWS CLI v2, AWS SAM CLI, and Python 3.12. `.github/workflows/deploy.yml` is kept dormant/optional if you later want CI/CD.)*

```powershell
$env:PATH = "$env:LOCALAPPDATA\Programs\Python\Python312;$env:LOCALAPPDATA\Programs\Python\Python312\Scripts;$env:PATH"
$env:SAM_CLI_TELEMETRY = "0"
sam validate --lint
sam build
sam deploy --stack-name personal-assistant-prod --region us-east-1 --resolve-s3 --capabilities CAPABILITY_IAM --no-confirm-changeset --no-fail-on-empty-changeset
```

## Updating the Telegram Webhook
```powershell
$url    = aws cloudformation describe-stacks --stack-name personal-assistant-prod --query "Stacks[0].Outputs[?OutputKey=='WebhookUrl'].OutputValue" --output text
$token  = aws ssm get-parameter --name "/personal-assistant/prod/telegram-bot-token" --query "Parameter.Value" --output text
$secret = aws ssm get-parameter --name "/personal-assistant/prod/telegram-webhook-secret" --query "Parameter.Value" --output text
$body   = @{ url = $url; secret_token = $secret } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "https://api.telegram.org/bot$token/setWebhook" -ContentType "application/json" -Body $body
```
