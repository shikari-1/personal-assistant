"""Unified Lambda handler for the Personal Assistant Telegram Bot."""

import os
import json
import hmac
import boto3
import urllib.request
import urllib.error
from datetime import datetime
import zoneinfo
import uuid

# AWS Service Clients
bedrock_client = boto3.client('bedrock-runtime', region_name='us-east-1')
dynamodb = boto3.resource('dynamodb', region_name='us-east-1')
TABLE_NAME = os.environ.get('DYNAMODB_TABLE_NAME', 'TelegramBotMemory')
table = dynamodb.Table(TABLE_NAME)
scheduler_client = boto3.client('scheduler', region_name='us-east-1')

MODEL_ID = "us.amazon.nova-pro-v1:0"
MAX_HISTORY = 40
COMPACT_KEEP_RECENT = 20
REMINDER_CONTEXT_MESSAGES = 10
TIMEZONE_NAME = "Asia/Kolkata"

# Grab configurations securely from environment
TELEGRAM_TOKEN = os.environ.get('TELEGRAM_BOT_TOKEN')
ALLOWED_USER_ID = os.environ.get('ALLOWED_USER_ID')
EVENTBRIDGE_ROLE_ARN = os.environ.get('EVENTBRIDGE_ROLE_ARN')
TELEGRAM_WEBHOOK_SECRET = os.environ.get('TELEGRAM_WEBHOOK_SECRET')

PROTOCOL = "https"
DOMAIN = "api.telegram.org"
TELEGRAM_URL = f"{PROTOCOL}://{DOMAIN}/bot{TELEGRAM_TOKEN}/sendMessage"

def get_now_ist():
    """Returns current timezone-aware datetime in IST plus formatted strings."""
    now = datetime.now(zoneinfo.ZoneInfo(TIMEZONE_NAME))
    return (
        now,
        now.strftime("%A, %B %d, %Y"),
        now.strftime("%I:%M %p IST"),
        now.strftime("%Y-%m-%dT%H:%M:%S"),
    )

def format_history_line(msg):
    """Formats a single history dict into a readable line with optional timestamp."""
    role = msg.get('role', 'user')
    text = msg.get('text', '')
    if msg.get('kind') == 'reminder':
        role = 'assistant (reminder sent)'
    ts = msg.get('ts')
    if ts:
        return f"[{ts}] {role}: {text}"
    return f"{role}: {text}"

def build_bedrock_messages(history, new_user_text, new_user_ts):
    """Builds strict alternating user/assistant messages for Bedrock Converse API."""
    turns = []
    leading_assistant_notes = []

    for msg in history:
        role = msg.get('role')
        if role not in ('user', 'assistant'):
            continue
        text = msg.get('text', '').strip()
        if not text:
            continue
        ts = msg.get('ts')
        # Put timestamps only on user turns so the LLM never mimics timestamp
        # prefixes or merged log lines in its own assistant replies.
        if role == 'user' and ts:
            formatted = f"[{ts}] {text}"
        elif msg.get('kind') == 'reminder':
            note = f"(Sent reminder at {ts}: {text})" if ts else f"(Sent reminder: {text})"
            if not turns:
                leading_assistant_notes.append(note)
                continue
            if turns[-1]['role'] == 'user':
                turns[-1]['text'] += f"\n\n{note}"
            else:
                turns.append({'role': 'user', 'text': note})
            continue
        else:
            formatted = text

        if not turns:
            if role == 'assistant':
                # Bedrock Converse requires the first turn to have role 'user'
                leading_assistant_notes.append(formatted)
                continue
            turns.append({'role': 'user', 'text': formatted})
        elif turns[-1]['role'] == role:
            # Merge consecutive turns with the same role (e.g. reminder + reminder)
            turns[-1]['text'] += f"\n\n{formatted}"
        else:
            turns.append({'role': role, 'text': formatted})

    new_formatted = f"[{new_user_ts}] {new_user_text}"
    if leading_assistant_notes:
        notes_block = "\n\n".join(leading_assistant_notes)
        prefix = f"(Prior assistant note(s):\n{notes_block})\n\n"
        if turns and turns[0]['role'] == 'user':
            turns[0]['text'] = prefix + turns[0]['text']
        else:
            new_formatted = prefix + new_formatted

    if turns and turns[-1]['role'] == 'user':
        turns[-1]['text'] += f"\n\n{new_formatted}"
    else:
        turns.append({'role': 'user', 'text': new_formatted})

    return [{'role': t['role'], 'content': [{'text': t['text']}]} for t in turns]

def get_memory(chat_id):
    """Retrieves conversation history and rolling summary from DynamoDB."""
    try:
        response = table.get_item(Key={'chat_id': str(chat_id)})
        if 'Item' in response:
            item = response['Item']
            return {
                'history': item.get('history', []),
                'running_summary': item.get('running_summary', ''),
            }
    except Exception as e:
        print(f"DEBUG DynamoDB Read Error: {str(e)}")
    return {'history': [], 'running_summary': ''}

def save_memory(chat_id, history, running_summary=None, updated_at=None):
    """Updates conversation history (and optionally running_summary) without wiping other attributes."""
    try:
        expr_parts = ['#h = :h']
        expr_names = {'#h': 'history'}
        expr_values = {':h': history[-MAX_HISTORY:]}

        if running_summary is not None:
            expr_parts.append('running_summary = :s')
            expr_values[':s'] = running_summary

        if updated_at:
            expr_parts.append('updated_at = :u')
            expr_values[':u'] = updated_at

        table.update_item(
            Key={'chat_id': str(chat_id)},
            UpdateExpression='SET ' + ', '.join(expr_parts),
            ExpressionAttributeNames=expr_names,
            ExpressionAttributeValues=expr_values,
        )
    except Exception as e:
        print(f"DEBUG DynamoDB Write Error: {str(e)}")

def generate_llm_response(system_prompt, messages, max_tokens=500, temperature=0.3):
    """Queries Bedrock Converse API with structured multi-turn messages."""
    try:
        response = bedrock_client.converse(
            modelId=MODEL_ID,
            messages=messages,
            system=[{"text": system_prompt}],
            inferenceConfig={"maxTokens": max_tokens, "temperature": temperature}
        )
        return response["output"]["message"]["content"][0]["text"]
    except Exception as e:
        print(f"DEBUG Bedrock Call Error: {str(e)}")
        return None

def generate_llm_text(system_prompt, user_content, max_tokens=500, temperature=0.3):
    """Single-turn helper wrapper around Bedrock Converse API."""
    conversation = [{"role": "user", "content": [{"text": user_content}]}]
    return generate_llm_response(system_prompt, conversation, max_tokens=max_tokens, temperature=temperature)

def compact_memory_if_needed(chat_id, history, running_summary, live_iso):
    """Summarizes oldest turns into running_summary when history exceeds MAX_HISTORY."""
    if len(history) <= MAX_HISTORY:
        return history, running_summary

    to_compact = history[:-COMPACT_KEEP_RECENT]
    kept = history[-COMPACT_KEEP_RECENT:]
    transcript = "\n".join(format_history_line(m) for m in to_compact)

    compaction_prompt = (
        "You maintain a concise rolling memory summary for a personal AI assistant. "
        "Merge the existing summary (if any) with the older conversation excerpt below. "
        "Preserve durable facts, user preferences, ongoing projects, people, commitments, "
        "and important reminder outcomes. Drop filler and small talk. "
        "Keep the summary factual, under 250 words, in concise bullet points. "
        "Output ONLY the updated summary."
    )
    user_payload = (
        f"Existing summary:\n{running_summary or '(none)'}\n\n"
        f"Older messages to fold in:\n{transcript}"
    )

    new_summary = generate_llm_text(compaction_prompt, user_payload, max_tokens=400, temperature=0.2)
    if new_summary:
        new_summary = new_summary.strip()
        save_memory(chat_id, kept, running_summary=new_summary, updated_at=live_iso)
        print(f"MEMORY COMPACTED: Folded {len(to_compact)} messages; kept {len(kept)} raw.")
        return kept, new_summary

    print("DEBUG Compaction skipped due to empty/failed LLM summary; trimming to MAX_HISTORY.")
    return history[-MAX_HISTORY:], running_summary

def send_telegram_reply(chat_id, text):
    """Sends a text message back to the user via Telegram (falls back to plain text on Markdown 400)."""
    if not TELEGRAM_TOKEN:
        print("ERROR: TELEGRAM_BOT_TOKEN is missing.")
        return
    payload = {"chat_id": chat_id, "text": text, "parse_mode": "Markdown"}
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(TELEGRAM_URL, data=data, headers={'Content-Type': 'application/json'})
    try:
        urllib.request.urlopen(req)
        print("Message sent successfully to Telegram")
    except urllib.error.HTTPError as e:
        err_body = e.read().decode('utf-8', errors='replace')
        print(f"Telegram HTTP {e.code}: {err_body}")
        if e.code == 400:
            # Retry once as plain text so unescaped Markdown chars (_, *, `) never drop a message
            plain_payload = {"chat_id": chat_id, "text": text}
            plain_data = json.dumps(plain_payload).encode('utf-8')
            plain_req = urllib.request.Request(TELEGRAM_URL, data=plain_data, headers={'Content-Type': 'application/json'})
            try:
                urllib.request.urlopen(plain_req)
                print("Message sent successfully to Telegram (plain text fallback)")
            except Exception as retry_err:
                print(f"Failed plain text fallback to Telegram: {retry_err}")
    except Exception as e:
        print(f"Failed to send Telegram message: {e}")

# =====================================================================
# CORE ROUTERS
# =====================================================================

def handle_scheduler_reminder(event):
    """Executes when EventBridge triggers an alarm."""
    chat_id = event.get('chat_id')
    task = event.get('task')
    _, live_date, live_time, live_iso = get_now_ist()

    print(f"ALARM TRIGGERED: Processing scheduled reminder for task: {task}")

    memory = get_memory(chat_id)
    history = memory['history']
    running_summary = memory['running_summary']

    recent_context = "\n".join(format_history_line(m) for m in history[-REMINDER_CONTEXT_MESSAGES:])
    summary_section = running_summary if running_summary else "(no prior summary yet)"

    SYSTEM_PROMPT = f"""
You are a proactive personal assistant delivering a scheduled reminder.
Current time: {live_date}, {live_time} (24-hour ISO local time: {live_iso}).

Use the long-term memory summary and recent conversation below to make the reminder specific,
helpful, and naturally contextual (reference why it matters or what the user mentioned if relevant).
Keep it under 2 sentences for notification screens. Do not wrap in markdown code blocks or add preamble.

Long-term memory summary:
{summary_section}
"""
    user_payload = (
        f"Recent conversation context:\n{recent_context or '(none)'}\n\n"
        f"Deliver reminder for this scheduled task: {task}"
    )
    flavored_reminder = generate_llm_text(SYSTEM_PROMPT, user_payload, max_tokens=200, temperature=0.4)

    if not flavored_reminder:
        flavored_reminder = f"⏰ Reminder: {task}"

    send_telegram_reply(chat_id, flavored_reminder)

    history.append({
        "role": "assistant",
        "text": flavored_reminder,
        "ts": live_iso,
        "kind": "reminder",
    })
    save_memory(chat_id, history, updated_at=live_iso)
    print("Memory updated with reminder event.")

def handle_user_message(body, context):
    """Executes when you send a fresh text message via Telegram."""
    chat_id = body['message']['chat']['id']
    sender_id = body['message'].get('from', {}).get('id')
    user_text = body['message']['text']

    # Fail-closed check: block everyone if ALLOWED_USER_ID is unset or doesn't match
    if (
        not ALLOWED_USER_ID
        or str(chat_id) != str(ALLOWED_USER_ID)
        or (sender_id is not None and str(sender_id) != str(ALLOWED_USER_ID))
    ):
        print(f"SECURITY BLOCK: Unauthorized Chat ID {chat_id} / Sender ID {sender_id}")
        return

    _, live_date, live_time, live_iso = get_now_ist()
    memory = get_memory(chat_id)
    history = memory['history']
    running_summary = memory['running_summary']

    summary_block = f"\nLong-term memory summary of earlier conversations:\n{running_summary}\n" if running_summary else ""

    SYSTEM_PROMPT = f"""
You are an advanced personal assistant with dual capabilities: natural conversation and structured reminder parsing.
Current context: Today is {live_date}, {live_time} (24-hour ISO local time: {live_iso}).
{summary_block}
Your output MUST always follow this exact structure split by a unique delimiter sequence (===EXTRACTION===):
[Your natural, human-friendly response to the user here]
===EXTRACTION===
{{
  "task": "Short human-readable description of what to remind the user about (never put 'create_reminder' here)",
  "time_expression": "raw time string used",
  "computed_timestamp": "24-hour ISO 8601 local time YYYY-MM-DDTHH:MM:SS (no timezone suffix; e.g., 00:53:00 for 12:53 AM, 12:53:00 for 12:53 PM) or null",
  "intent": "create_reminder" or "conversational"
}}
Rules: No markdown wrappers around JSON. Always compute computed_timestamp in 24-hour time relative to {live_iso}. Never emit internal tags like [SYSTEM NOTIFICATION: ...] or timestamps in your reply text. When setting a reminder, only briefly confirm it is scheduled — do not include or preview what will be said in the reminder message itself.
"""

    messages = build_bedrock_messages(history, user_text, live_iso)
    raw_ai_output = generate_llm_response(SYSTEM_PROMPT, messages)
    if not raw_ai_output:
        send_telegram_reply(chat_id, "⚠️ Couldn't reach the AI model right now. Check CloudWatch logs.")
        return

    if "===EXTRACTION===" in raw_ai_output:
        human_message, extraction_str = raw_ai_output.split("===EXTRACTION===", 1)
        human_message = human_message.strip()
        try:
            metadata = json.loads(extraction_str.strip())
        except Exception:
            metadata = {"intent": "conversational"}
    else:
        human_message = raw_ai_output
        metadata = {"intent": "conversational"}

    history.append({"role": "user", "text": user_text, "ts": live_iso})
    history.append({"role": "assistant", "text": human_message, "ts": live_iso})
    save_memory(chat_id, history, updated_at=live_iso)
    
    # -------------------------------------------------------------
    # EVENTBRIDGE SCHEDULER INTEGRATION
    # -------------------------------------------------------------
    if metadata.get("intent") == "create_reminder":
        timestamp = metadata.get("computed_timestamp")
        task = metadata.get("task")
        
        if timestamp and task and EVENTBRIDGE_ROLE_ARN:
            
            # AWS EventBridge 'at()' format expects exactly YYYY-MM-DDTHH:MM:SS
            # We slice the first 19 characters to strip any timezone offsets (+05:30 or Z)
            clean_timestamp = str(timestamp)[:19]
            
            schedule_name = f"bot-alarm-{chat_id}-{str(uuid.uuid4())[:8]}"
            
            target_payload = {
                "trigger_source": "eventbridge_scheduler",
                "chat_id": chat_id,
                "task": task
            }
            
            try:
                scheduler_client.create_schedule(
                    Name=schedule_name,
                    ScheduleExpression=f"at({clean_timestamp})",
                    ScheduleExpressionTimezone=TIMEZONE_NAME,
                    FlexibleTimeWindow={'Mode': 'OFF'},
                    ActionAfterCompletion='DELETE',
                    Target={
                        'Arn': context.invoked_function_arn,
                        'RoleArn': EVENTBRIDGE_ROLE_ARN,
                        'Input': json.dumps(target_payload)
                    }
                )
                formatted_reply = f"✅ {human_message}\n\n*(Alarm successfully set for {clean_timestamp} IST)*"
            except Exception as e:
                print(f"DEBUG Scheduler Error: {str(e)}")
                formatted_reply = f"⚠️ {human_message}\n\n*(Note: I understood the task, but failed to set the AWS alarm clock. Check IAM permissions.)*"
        else:
             formatted_reply = f"⚠️ {human_message}\n\n*(System Error: Missing timestamp or EVENTBRIDGE_ROLE_ARN)*"
    else:
        formatted_reply = human_message

    send_telegram_reply(chat_id, formatted_reply)

    # Compact after replying so the user never waits on a second LLM call
    compact_memory_if_needed(chat_id, history, running_summary, live_iso)

# =====================================================================
# MAIN ENTRY POINT
# =====================================================================
def lambda_handler(event, context):
    try:
        # Check if the trigger source is our EventBridge Scheduler
        if isinstance(event, dict) and event.get('trigger_source') == 'eventbridge_scheduler':
            handle_scheduler_reminder(event)
            return {'statusCode': 200, 'body': 'Reminder executed and logged to memory'}
            
        # Verify Telegram webhook secret header before parsing body (fail-closed)
        headers = {k.lower(): v for k, v in (event.get('headers') or {}).items()}
        provided_secret = headers.get('x-telegram-bot-api-secret-token', '')
        if not TELEGRAM_WEBHOOK_SECRET or not hmac.compare_digest(provided_secret, TELEGRAM_WEBHOOK_SECRET):
            print("SECURITY BLOCK: Invalid or missing webhook secret token")
            return {'statusCode': 403, 'body': 'Forbidden'}

        # Otherwise, handle it as an incoming HTTP webhook from API Gateway
        if 'body' in event and event['body']:
            body = json.loads(event['body'])
            if 'message' in body and 'text' in body['message']:
                handle_user_message(body, context)
            return {'statusCode': 200, 'body': 'OK'}
            
        return {'statusCode': 400, 'body': 'Bad Request'}
        
    except Exception as e:
        print(f"FATAL HANDLER ERROR: {str(e)}")
        return {'statusCode': 500, 'body': 'Internal Server Error'}
