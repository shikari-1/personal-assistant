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
MAX_HISTORY = 10 

# Grab configurations securely from environment
TELEGRAM_TOKEN = os.environ.get('TELEGRAM_BOT_TOKEN')
ALLOWED_USER_ID = os.environ.get('ALLOWED_USER_ID')
EVENTBRIDGE_ROLE_ARN = os.environ.get('EVENTBRIDGE_ROLE_ARN')
TELEGRAM_WEBHOOK_SECRET = os.environ.get('TELEGRAM_WEBHOOK_SECRET')

PROTOCOL = "https"
DOMAIN = "api.telegram.org"
TELEGRAM_URL = f"{PROTOCOL}://{DOMAIN}/bot{TELEGRAM_TOKEN}/sendMessage"

def get_chat_history(chat_id):
    """Retrieves conversation history from DynamoDB."""
    try:
        response = table.get_item(Key={'chat_id': str(chat_id)})
        if 'Item' in response:
            return response['Item'].get('history', [])
    except Exception as e:
        print(f"DEBUG DynamoDB Read Error: {str(e)}")
    return []

def save_chat_history(chat_id, history):
    """Saves updated conversation history back to DynamoDB."""
    try:
        table.put_item(Item={
            'chat_id': str(chat_id),
            'history': history[-MAX_HISTORY:]
        })
    except Exception as e:
        print(f"DEBUG DynamoDB Write Error: {str(e)}")

def generate_llm_text(system_prompt, user_content):
    """Generic helper to query Bedrock Nova Pro."""
    conversation = [{"role": "user", "content": [{"text": user_content}]}]
    try:
        response = bedrock_client.converse(
            modelId=MODEL_ID,
            messages=conversation,
            system=[{"text": system_prompt}],
            inferenceConfig={"maxTokens": 500, "temperature": 0.3}
        )
        return response["output"]["message"]["content"][0]["text"]
    except Exception as e:
        print(f"DEBUG Bedrock Call Error: {str(e)}")
        return None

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
    
    print(f"ALARM TRIGGERED: Processing scheduled reminder for task: {task}")
    
    history = get_chat_history(chat_id)
    
    SYSTEM_PROMPT = """
You are a proactive personal assistant delivering a scheduled reminder.
Generate a short, engaging, and professional nudge based on the task provided.
Weave in a highly contextual assistant personality. Keep it under 2 sentences for notification screens.
Do not wrap in markdown code blocks or add introductory preamble.
"""
    user_payload = f"Deliver reminder for this scheduled task: {task}"
    flavored_reminder = generate_llm_text(SYSTEM_PROMPT, user_payload)
    
    if not flavored_reminder:
        flavored_reminder = f"⏰ **Reminder:** {task}"
        
    send_telegram_reply(chat_id, flavored_reminder)
    
    history.append({"role": "assistant", "text": f"[SYSTEM NOTIFICATION: User was proactively reminded: '{flavored_reminder}']"})
    save_chat_history(chat_id, history)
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
        
    ist_zone = zoneinfo.ZoneInfo("Asia/Kolkata")
    now = datetime.now(ist_zone)
    live_date = now.strftime("%A, %B %d, %Y")
    live_time = now.strftime("%I:%M %p IST")
    live_iso = now.strftime("%Y-%m-%dT%H:%M:%S")

    SYSTEM_PROMPT = f"""
You are an advanced personal assistant with dual capabilities: natural conversation and structured reminder parsing.
Current context: Today is {live_date}, {live_time} (24-hour ISO local time: {live_iso}).

Your output MUST always follow this exact structure split by a unique delimiter sequence (===EXTRACTION===):
[Your natural, human-friendly response to the user here]
===EXTRACTION===
{{
  "task": "Short human-readable description of what to remind the user about (never put 'create_reminder' here)",
  "time_expression": "raw time string used",
  "computed_timestamp": "24-hour ISO 8601 local time YYYY-MM-DDTHH:MM:SS (no timezone suffix; e.g., 00:53:00 for 12:53 AM, 12:53:00 for 12:53 PM) or null",
  "intent": "create_reminder" or "conversational"
}}
Rules: No markdown wrappers around JSON. Always compute computed_timestamp in 24-hour time relative to {live_iso}.
"""
    
    history = get_chat_history(chat_id)
    
    conversation_str = ""
    for msg in history:
        conversation_str += f"{msg['role']}: {msg['text']}\n"
    conversation_str += f"user: {user_text}"

    raw_ai_output = generate_llm_text(SYSTEM_PROMPT, conversation_str)
    if not raw_ai_output:
        send_telegram_reply(chat_id, "⚠️ Couldn't reach the AI model right now. Check CloudWatch logs.")
        return

    if "===EXTRACTION===" in raw_ai_output:
        human_message, extraction_str = raw_ai_output.split("===EXTRACTION===", 1)
        human_message = human_message.strip()
        try:
            metadata = json.loads(extraction_str.strip())
        except:
            metadata = {"intent": "conversational"}
    else:
        human_message = raw_ai_output
        metadata = {"intent": "conversational"}
            
    history.append({"role": "user", "text": user_text})
    history.append({"role": "assistant", "text": human_message})
    save_chat_history(chat_id, history)
    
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
                    ScheduleExpressionTimezone="Asia/Kolkata",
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
