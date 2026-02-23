"""
Week 2: Pipecat IVR Integration - LATENCY OPTIMIZED v3
Connects Plivo phone calls to Pipecat voice bot via WebSocket.

LATENCY OPTIMIZATIONS:
- Deepgram Nova-2 for STT (~100-200ms)
- Deepgram Aura for TTS with TRUE STREAMING (~150ms to first audio!)
- Audio chunks sent to Plivo as they arrive, not waiting for full generation
- Single API provider for both STT and TTS (simpler, faster)
- Reduced silence detection (0.8s)
- Direct mulaw 8kHz output - no format conversion needed

Day 7 Features:
- Better interruption handling (stop TTS when caller speaks)
- Conversation memory with context references
- Graceful ending flow
- Error handling with retries
- Call summary generation

Architecture:
  Phone Call → Plivo → WebSocket → Pipecat Pipeline → Audio back to caller

Run with Python 3.11:
  python3.11 pipecat_ivr.py
"""

import os
import asyncio
import base64
import glob
import io
import json
import struct
import time
import traceback
import wave
from contextlib import asynccontextmanager
from datetime import datetime
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, Request
from fastapi.responses import Response
import httpx
from openai import AsyncOpenAI
import uvicorn

load_dotenv()

# ============ CALL LOGGING ============
CALL_LOGS_DIR = "/tmp/call_logs"
os.makedirs(CALL_LOGS_DIR, exist_ok=True)

# Persistent HTTP client for Deepgram/OpenAI API calls (connection pooling)
_http_client: httpx.AsyncClient | None = None

def get_http_client() -> httpx.AsyncClient:
    """Get the persistent httpx client."""
    global _http_client
    if _http_client is None:
        _http_client = httpx.AsyncClient(timeout=30)
    return _http_client

@asynccontextmanager
async def lifespan(app):
    """Manage httpx client lifecycle."""
    global _http_client
    _http_client = httpx.AsyncClient(timeout=30)
    yield
    await _http_client.aclose()

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")  # For STT + TTS (streaming)
PLIVO_AUTH_ID = os.getenv("PLIVO_AUTH_ID")
PLIVO_AUTH_TOKEN = os.getenv("PLIVO_AUTH_TOKEN")
DATABASE_URL = os.getenv("DATABASE_URL")  # Railway PostgreSQL


# ============ DATABASE SETUP ============
def init_database():
    """Initialize PostgreSQL database for call logs."""
    if not DATABASE_URL:
        print("DATABASE_URL not set - call logs will only be saved to /tmp", flush=True)
        return False

    try:
        import psycopg2
        conn = psycopg2.connect(DATABASE_URL)
        cur = conn.cursor()

        # Create call_logs table
        cur.execute("""
            CREATE TABLE IF NOT EXISTS call_logs (
                id SERIAL PRIMARY KEY,
                call_id VARCHAR(100),
                start_time TIMESTAMP,
                end_time TIMESTAMP,
                duration_seconds FLOAT,
                summary TEXT,
                transcript JSONB,
                message_count INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        conn.commit()
        cur.close()
        conn.close()
        print("PostgreSQL database initialized!", flush=True)
        return True

    except Exception as e:
        print(f"Database init error: {e}", flush=True)
        return False


def save_call_to_db(call_id: str, start_time, duration: float, summary: str, transcript: list, message_count: int):
    """Save call log to PostgreSQL."""
    if not DATABASE_URL:
        return False

    try:
        import psycopg2

        conn = psycopg2.connect(DATABASE_URL)
        cur = conn.cursor()

        cur.execute("""
            INSERT INTO call_logs (call_id, start_time, end_time, duration_seconds, summary, transcript, message_count)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """, (
            call_id,
            start_time,
            datetime.now(),
            duration,
            summary,
            json.dumps(transcript),
            message_count
        ))

        conn.commit()
        cur.close()
        conn.close()
        print(f"Call saved to PostgreSQL: {call_id}", flush=True)
        return True

    except Exception as e:
        print(f"Database save error: {e}", flush=True)
        return False


def get_call_logs_from_db(limit: int = 10):
    """Get recent call logs from PostgreSQL."""
    if not DATABASE_URL:
        return []

    try:
        import psycopg2

        conn = psycopg2.connect(DATABASE_URL)
        cur = conn.cursor()

        cur.execute("""
            SELECT call_id, start_time, duration_seconds, summary, message_count, created_at
            FROM call_logs
            ORDER BY created_at DESC
            LIMIT %s
        """, (limit,))

        rows = cur.fetchall()
        cur.close()
        conn.close()

        logs = []
        for row in rows:
            logs.append({
                "call_id": row[0],
                "start_time": row[1].isoformat() if row[1] else None,
                "duration_seconds": row[2],
                "summary": row[3],
                "message_count": row[4],
                "created_at": row[5].isoformat() if row[5] else None
            })

        return logs

    except Exception as e:
        print(f"Database read error: {e}", flush=True)
        return []

app = FastAPI(title="Pipecat IVR Integration", lifespan=lifespan)


# === DEEPGRAM AURA TRUE STREAMING TTS ===
# Streams audio chunks to Plivo AS they arrive from Deepgram
# First audio plays in ~150ms, not waiting for full generation

async def stream_tts_to_plivo(text: str, websocket, is_speaking_flag: dict) -> bool:
    """Stream TTS audio directly to Plivo as chunks arrive from Deepgram.

    TRUE STREAMING: First audio chunk plays in ~150ms while rest generates.
    Returns True if successful, False if failed.
    """
    if not DEEPGRAM_API_KEY:
        print("DEEPGRAM_API_KEY not set", flush=True)
        return False

    tts_start = time.time()
    first_chunk_time = None
    total_bytes = 0
    chunk_count = 0

    try:
        client = get_http_client()
        async with client.stream(
            "POST",
            "https://api.deepgram.com/v1/speak",
            headers={
                "Authorization": f"Token {DEEPGRAM_API_KEY}",
                "Content-Type": "application/json"
            },
            params={
                "model": "aura-asteria-en",
                "encoding": "mulaw",
                "sample_rate": 8000,
                "container": "none"
            },
            json={"text": text},
            timeout=30
        ) as response:

            if response.status_code != 200:
                error_text = await response.aread()
                print(f"Deepgram TTS error: {response.status_code} - {error_text}", flush=True)
                return False

            is_speaking_flag["value"] = True
            audio_buffer = bytearray()
            was_interrupted = False

            async for chunk in response.aiter_bytes(chunk_size=640):
                # Check for interruption - stop sending audio immediately
                if is_speaking_flag.get("interrupted", False):
                    print("TTS interrupted by user speech, stopping stream", flush=True)
                    was_interrupted = True
                    break

                if not chunk:
                    continue

                # Track first chunk latency
                if first_chunk_time is None:
                    first_chunk_time = time.time()
                    first_chunk_latency = (first_chunk_time - tts_start) * 1000
                    print(f"TTS first chunk in {first_chunk_latency:.0f}ms", flush=True)

                # Add to buffer
                audio_buffer.extend(chunk)
                total_bytes += len(chunk)

                # Send complete 640-byte chunks to Plivo immediately
                while len(audio_buffer) >= 640:
                    chunk_to_send = bytes(audio_buffer[:640])
                    audio_buffer = audio_buffer[640:]

                    await websocket.send_text(json.dumps({
                        "event": "playAudio",
                        "media": {
                            "contentType": "audio/x-mulaw",
                            "sampleRate": 8000,
                            "payload": base64.b64encode(chunk_to_send).decode("utf-8")
                        }
                    }))
                    chunk_count += 1
                    await asyncio.sleep(0.02)  # Small delay to prevent overwhelming

            # Send any remaining audio (only if not interrupted)
            if audio_buffer and not was_interrupted:
                await websocket.send_text(json.dumps({
                    "event": "playAudio",
                    "media": {
                        "contentType": "audio/x-mulaw",
                        "sampleRate": 8000,
                        "payload": base64.b64encode(bytes(audio_buffer)).decode("utf-8")
                    }
                }))
                chunk_count += 1

        total_time = (time.time() - tts_start) * 1000
        if was_interrupted:
            print(f"TTS interrupted after {total_bytes} bytes in {chunk_count} chunks, {total_time:.0f}ms", flush=True)
        else:
            print(f"TTS streamed {total_bytes} bytes in {chunk_count} chunks, total {total_time:.0f}ms", flush=True)
        is_speaking_flag["value"] = False
        return True

    except Exception as e:
        print(f"Streaming TTS error: {e}", flush=True)
        is_speaking_flag["value"] = False
        return False


# Fallback batch TTS (non-streaming)
async def generate_tts_audio(text: str, max_retries: int = 2) -> bytes:
    """Fallback: Generate TTS audio in batch mode (non-streaming)."""
    if not DEEPGRAM_API_KEY:
        print("DEEPGRAM_API_KEY not set, falling back to OpenAI TTS", flush=True)
        return await generate_tts_audio_openai_fallback(text)

    tts_start = time.time()

    try:
        client = get_http_client()
        response = await client.post(
            "https://api.deepgram.com/v1/speak",
            headers={
                "Authorization": f"Token {DEEPGRAM_API_KEY}",
                "Content-Type": "application/json"
            },
            params={
                "model": "aura-asteria-en",
                "encoding": "mulaw",
                "sample_rate": 8000,
                "container": "none"
            },
            json={"text": text},
            timeout=15
        )

        if response.status_code != 200:
            print(f"Deepgram TTS error: {response.status_code}", flush=True)
            return await generate_tts_audio_openai_fallback(text)

        tts_duration = (time.time() - tts_start) * 1000
        print(f"Deepgram TTS (batch) completed in {tts_duration:.0f}ms", flush=True)
        return response.content

    except Exception as e:
        print(f"Deepgram TTS error: {e}", flush=True)
        return await generate_tts_audio_openai_fallback(text)


async def generate_tts_audio_openai_fallback(text: str) -> bytes:
    """Fallback to OpenAI TTS if Deepgram fails."""
    print("Using OpenAI TTS fallback...", flush=True)

    try:
        client = get_http_client()
        response = await client.post(
            "https://api.openai.com/v1/audio/speech",
            headers={
                "Authorization": f"Bearer {OPENAI_API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": "tts-1",
                "input": text,
                "voice": "nova",
                "response_format": "pcm"  # Raw PCM, needs conversion
            },
            timeout=30
        )

        if response.status_code != 200:
            print(f"OpenAI TTS fallback error: {response.status_code}", flush=True)
            return None

        # Convert PCM to mulaw (simple conversion, no pydub needed)
        pcm_data = response.content
        mulaw_data = bytearray()

        # Simple PCM to mulaw conversion
        for i in range(0, len(pcm_data), 2):
            if i + 1 < len(pcm_data):
                sample = int.from_bytes(pcm_data[i:i+2], 'little', signed=True)
                mulaw_data.append(pcm_to_mulaw_byte(sample))

        return bytes(mulaw_data)

    except Exception as e:
        print(f"OpenAI TTS fallback error: {e}", flush=True)
        return None


def pcm_to_mulaw_byte(sample: int) -> int:
    """Convert a 16-bit PCM sample to mulaw."""
    MULAW_MAX = 0x1FFF
    MULAW_BIAS = 33

    sign = 0
    if sample < 0:
        sign = 0x80
        sample = -sample

    sample = min(sample + MULAW_BIAS, MULAW_MAX)

    exponent = 7
    for exp in range(8):
        if sample < (1 << (exp + 8)):
            exponent = exp
            break

    mantissa = (sample >> (exponent + 3)) & 0x0F
    mulaw_byte = ~(sign | (exponent << 4) | mantissa) & 0xFF
    return mulaw_byte


# Deepgram STT - much faster than Whisper (~200-400ms vs 500-1500ms)
async def transcribe_with_deepgram(audio_bytes: bytes, sample_rate: int = 8000) -> str:
    """Transcribe audio using Deepgram's fast STT API."""
    if not DEEPGRAM_API_KEY:
        print("DEEPGRAM_API_KEY not set, falling back to Whisper", flush=True)
        return None

    try:
        client = get_http_client()
        response = await client.post(
            "https://api.deepgram.com/v1/listen",
            headers={
                "Authorization": f"Token {DEEPGRAM_API_KEY}",
                "Content-Type": "audio/wav"
            },
            params={
                "model": "nova-2",  # Fastest and most accurate model
                "language": "en",
                "smart_format": "true",
                "punctuate": "true",
                "encoding": "linear16",
                "sample_rate": sample_rate,
                "channels": 1
            },
            content=audio_bytes,
            timeout=10  # Deepgram is fast, 10s should be plenty
        )

        if response.status_code != 200:
            print(f"Deepgram error: {response.status_code} - {response.text}", flush=True)
            return None

        result = response.json()
        transcript = result.get("results", {}).get("channels", [{}])[0].get("alternatives", [{}])[0].get("transcript", "")
        return transcript.strip()

    except Exception as e:
        print(f"Deepgram transcription error: {e}", flush=True)
        return None


# Fallback TTS for when main TTS fails
async def generate_fallback_response(error_type: str) -> str:
    """Return a simple fallback message when TTS/STT/LLM fails."""
    fallbacks = {
        "stt": "I'm having trouble hearing you. Could you please repeat that?",
        "llm": "One moment please, I'm processing your request.",
        "tts": "I understand. Is there anything else I can help with?",
        "general": "I apologize for the technical difficulty. Please try again."
    }
    return fallbacks.get(error_type, fallbacks["general"])


# Day 7: Generate call summary at end of call
async def generate_call_summary(call_id: str, transcript: list, start_time, openai_client) -> dict:
    """Generate a 1-2 sentence summary of the call and save to PostgreSQL."""

    try:
        call_duration = (datetime.now() - start_time).total_seconds()

        # Format transcript for summary
        transcript_text = "\n".join([f"{speaker}: {text}" for speaker, text in transcript])

        # Generate summary with GPT
        summary_response = await openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Generate a brief 1-2 sentence summary of this customer service call. Focus on what the caller wanted and the outcome."},
                {"role": "user", "content": f"Call transcript:\n{transcript_text}"}
            ],
            max_tokens=100
        )

        summary = summary_response.choices[0].message.content.strip()

        # Create call log entry
        call_log = {
            "call_id": call_id,
            "start_time": start_time.isoformat(),
            "duration_seconds": round(call_duration, 1),
            "summary": summary,
            "transcript": transcript,
            "message_count": len(transcript)
        }

        # Save to PostgreSQL (primary storage)
        db_saved = save_call_to_db(
            call_id=call_id,
            start_time=start_time,
            duration=round(call_duration, 1),
            summary=summary,
            transcript=transcript,
            message_count=len(transcript)
        )

        # Also save to file as backup
        log_file = f"{CALL_LOGS_DIR}/call_{call_id}_{start_time.strftime('%Y%m%d_%H%M%S')}.json"
        try:
            with open(log_file, 'w') as f:
                json.dump(call_log, f, indent=2, default=str)
        except:
            pass  # File backup is optional

        print(f"\n{'='*50}", flush=True)
        print(f"CALL SUMMARY", flush=True)
        print(f"{'='*50}", flush=True)
        print(f"Duration: {call_duration:.1f}s", flush=True)
        print(f"Messages: {len(transcript)}", flush=True)
        print(f"Summary: {summary}", flush=True)
        print(f"Saved to DB: {'Yes' if db_saved else 'No (file only)'}", flush=True)
        print(f"{'='*50}\n", flush=True)

        return call_log

    except Exception as e:
        print(f"Error generating call summary: {e}", flush=True)
        return None


# ============ KNOWLEDGE BASE ============
# Add your company info, FAQs, product details here

KNOWLEDGE_BASE = {
    # Company Information
    "business_hours": {
        "keywords": ["hours", "open", "close", "timing", "when are you open", "working hours"],
        "answer": "We're open Monday through Friday from 9 AM to 6 PM, and Saturday from 10 AM to 4 PM. We're closed on Sundays."
    },
    "location": {
        "keywords": ["address", "location", "where", "office", "visit", "directions"],
        "answer": "Our office is located at 123 Tech Street, Koramangala, Bangalore. We're near the Metro station."
    },
    "contact": {
        "keywords": ["contact", "email", "phone", "reach", "call", "support email"],
        "answer": "You can reach us by email at support@techcorp.com or call our support line at 1800-123-4567."
    },

    # Products & Pricing
    "pricing": {
        "keywords": ["price", "cost", "pricing", "plans", "subscription", "how much", "rates"],
        "answer": "We have three plans: Basic at $9.99 per month with 10GB storage, Pro at $19.99 per month with 100GB storage, and Enterprise with custom pricing for unlimited storage."
    },
    "basic_plan": {
        "keywords": ["basic plan", "starter", "cheapest", "entry level"],
        "answer": "Our Basic plan is $9.99 per month. It includes 10GB storage, email support, and access to core features. Great for individuals."
    },
    "pro_plan": {
        "keywords": ["pro plan", "professional", "premium"],
        "answer": "Our Pro plan is $19.99 per month. It includes 100GB storage, priority support, advanced analytics, and API access. Perfect for small teams."
    },
    "enterprise_plan": {
        "keywords": ["enterprise", "business", "corporate", "custom"],
        "answer": "Our Enterprise plan has custom pricing based on your needs. It includes unlimited storage, dedicated support, custom integrations, and SLA guarantees. Contact sales for a quote."
    },

    # Policies
    "return_policy": {
        "keywords": ["return", "refund", "money back", "cancel", "cancellation"],
        "answer": "We offer a 30-day money-back guarantee. If you're not satisfied, contact support within 30 days of purchase for a full refund. No questions asked."
    },
    "shipping": {
        "keywords": ["shipping", "delivery", "how long", "ship time", "when will i get"],
        "answer": "Standard shipping takes 3 to 5 business days. Express shipping is available for 1 to 2 day delivery at an additional cost."
    },
    "warranty": {
        "keywords": ["warranty", "guarantee", "broken", "defect", "repair"],
        "answer": "All our products come with a 1-year warranty covering manufacturing defects. Extended warranty options are available at checkout."
    },

    # Technical Support
    "reset_password": {
        "keywords": ["password", "reset", "forgot", "login", "can't login", "locked out"],
        "answer": "To reset your password, go to the login page and click 'Forgot Password'. Enter your email and we'll send you a reset link. The link expires in 24 hours."
    },
    "account_setup": {
        "keywords": ["setup", "get started", "create account", "sign up", "register"],
        "answer": "To create an account, visit our website and click 'Sign Up'. Enter your email, create a password, and verify your email. Setup takes less than 2 minutes."
    },
    "technical_issues": {
        "keywords": ["not working", "bug", "error", "problem", "issue", "broken", "help"],
        "answer": "I'm sorry you're experiencing issues. For technical problems, please email support@techcorp.com with details of the issue, or call our tech support at 1800-123-4567 option 2."
    },

    # Sales & Orders
    "order_status": {
        "keywords": ["order status", "track", "where is my order", "order number", "tracking"],
        "answer": "To check your order status, visit our website and go to 'My Orders', or give me your order number and I can look it up for you."
    },
    "bulk_discount": {
        "keywords": ["bulk", "discount", "wholesale", "volume", "many licenses"],
        "answer": "Yes, we offer bulk discounts for orders of 10 or more licenses. Contact our sales team at sales@techcorp.com for a custom quote."
    },
    "payment_methods": {
        "keywords": ["payment", "pay", "credit card", "paypal", "how to pay"],
        "answer": "We accept all major credit cards, PayPal, and bank transfers for annual plans. Enterprise customers can also pay by invoice."
    },
}


def search_knowledge_base(query: str) -> str:
    """
    Search the knowledge base for relevant information.
    Returns the best matching answer or a fallback message.
    """
    query_lower = query.lower()
    best_match = None
    best_score = 0

    for topic, data in KNOWLEDGE_BASE.items():
        score = 0
        for keyword in data["keywords"]:
            if keyword in query_lower:
                # Longer keyword matches are better
                score += len(keyword)

        if score > best_score:
            best_score = score
            best_match = data["answer"]

    if best_match:
        return best_match
    else:
        return None  # No match found


# Function calling tools for OpenAI
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Search the company knowledge base for information about products, pricing, policies, hours, support, etc. Use this when the user asks a question about the company or its services.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The user's question or topic to search for"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up the status of an order by order ID",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order ID to look up"
                    }
                },
                "required": ["order_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_callback",
            "description": "Schedule a callback from a human agent",
            "parameters": {
                "type": "object",
                "properties": {
                    "department": {
                        "type": "string",
                        "enum": ["sales", "support", "billing"],
                        "description": "Which department should call back"
                    },
                    "preferred_time": {
                        "type": "string",
                        "description": "When the customer prefers to be called back"
                    }
                },
                "required": ["department"]
            }
        }
    }
]


def execute_function(function_name: str, arguments: dict) -> str:
    """Execute a function call and return the result."""
    if function_name == "search_knowledge":
        result = search_knowledge_base(arguments.get("query", ""))
        if result:
            return result
        else:
            return "I don't have specific information about that in my knowledge base. Would you like me to connect you with a human agent?"

    elif function_name == "lookup_order":
        order_id = arguments.get("order_id", "unknown")
        # Mock order lookup
        return f"Order {order_id} is currently in transit and expected to be delivered within 2-3 business days. You'll receive a tracking email shortly."

    elif function_name == "schedule_callback":
        department = arguments.get("department", "support")
        preferred_time = arguments.get("preferred_time", "as soon as possible")
        # Mock callback scheduling
        return f"I've scheduled a callback from our {department} team for {preferred_time}. They'll call you at this number. Is there anything else I can help with?"

    else:
        return "I'm sorry, I couldn't process that request."


# ============ WebSocket Handler ============

@app.websocket("/ws/audio")
async def websocket_handler(websocket: WebSocket):
    """
    WebSocket endpoint for Plivo audio streaming.
    Handles Plivo's JSON message format and processes audio.
    """
    await websocket.accept()

    openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)

    print(f"\n{'='*50}", flush=True)
    print(f"WEBSOCKET CONNECTED", flush=True)
    print(f"{'='*50}\n", flush=True)

    stream_id = None
    call_id = None
    audio_buffer = bytearray()
    is_speaking_flag = {"value": False, "interrupted": False}  # Shared flag for TTS state
    last_response_time = 0  # Timestamp of last AI response
    last_audio_time = 0  # Timestamp of last audio chunk with speech
    last_silence_time = 0  # Timestamp when silence started
    MIN_PAUSE_AFTER_SPEECH = 1.0  # Wait 1.0 seconds after AI speaks before processing (reduced from 1.5)
    SILENCE_DURATION_TO_PROCESS = 0.8  # Process after 0.8s of silence (reduced from 1.2s for faster response)
    MIN_AUDIO_LENGTH = 4000  # Minimum audio to process (0.5 second)
    ENERGY_THRESHOLD = 500  # Audio energy threshold for speech detection (tune this)

    # Track speech state
    user_is_speaking = False

    # Goodbye flow state
    pending_goodbye = False  # True when we've asked "any other questions?"
    NO_RESPONSES = ["no", "nope", "no thanks", "nothing", "that's all", "i'm good",
                    "no i'm good", "nope that's it", "no questions", "nothing else",
                    "all good", "i'm fine", "no thank you"]

    def calculate_audio_energy(audio_chunk):
        """Calculate the energy/volume of audio chunk to detect speech."""
        if len(audio_chunk) == 0:
            return 0
        # Decode mulaw and calculate RMS energy
        total = 0
        for byte in audio_chunk:
            # Simple mulaw decode for energy calculation
            byte = ~byte & 0xFF
            sign = (byte & 0x80)
            exponent = (byte >> 4) & 0x07
            mantissa = byte & 0x0F
            sample = ((mantissa << 3) + 0x84) << exponent
            sample -= 0x84
            if sign:
                sample = -sample
            total += sample * sample
        return (total / len(audio_chunk)) ** 0.5  # RMS

    # Exit phrases - must be CLEAR exit intent (not just "thank you" or "thanks")
    EXIT_PHRASES = [
        # Direct goodbyes (these are clear exit signals)
        "goodbye", "bye", "bye bye", "good bye", "bye for now", "bye now",
        # Clear completion phrases
        "that's all", "that's it", "nothing else", "no more questions",
        "i'm done", "all done", "we're done", "that's everything",
        # Thank you + EXPLICIT bye/done (not just "thank you" alone)
        "thank you bye", "thanks bye", "thank you goodbye", "thanks that's all",
        "thanks i'm done", "thank you that's it", "thanks i'm good now",
        # Clear ending intent
        "end call", "hang up", "disconnect", "end the call", "cut the call",
        "gotta go", "have to go", "need to go", "i'll let you go",
        # Informal clear exits
        "okay bye", "alright bye", "okay that's all", "alright that's it",
        "i think i'm done", "i think that's all", "i guess that's it",
        "nope that's all", "no that's it", "no i'm done",
    ]

    # NOT exit phrases - these are just acknowledgments (not exit signals)
    NOT_EXIT_PHRASES = [
        "thank you", "thanks", "thank you so much", "thanks a lot", "thanks so much",
        "okay", "ok", "got it", "alright", "cool", "great", "perfect", "awesome",
        "i see", "i understand", "understood", "makes sense", "that helps",
        "wonderful", "excellent", "fantastic", "amazing", "sure", "right"
    ]

    # Day 7: Call transcript for summary generation
    call_transcript = []  # Store (speaker, text) tuples
    call_start_time = datetime.now()

    conversation = [
        {
            "role": "system",
            "content": """You are a friendly AI phone assistant for TechCorp on a voice call.

CAPABILITIES:
- You have access to a knowledge base with company info, pricing, policies, and FAQs
- You can look up order status if the customer provides an order ID
- You can schedule callbacks from human agents (sales, support, or billing)

RULES:
1. Keep responses brief (1-2 sentences max) - this is a phone call, not text.
2. Be natural and conversational. No bullet points or formatting.
3. Use the search_knowledge function when users ask about company info, pricing, hours, policies, etc.
4. Use lookup_order when they ask about an order (ask for order ID if not provided).
5. Use schedule_callback if they want to speak to a human or need help you can't provide.
6. If the user's message seems garbled or unclear, ask them to repeat.
7. Don't ask "how can I help" repeatedly.

CONVERSATION MEMORY (Day 7):
- Remember what was discussed earlier in the call
- Use phrases like "As I mentioned earlier...", "Going back to your question about...", "You asked about X earlier..."
- If user asks the same thing twice, gently reference you already covered it
- Keep context of the entire conversation

GRACEFUL FLOW:
- After answering a question, occasionally ask "Is there anything else I can help you with?"
- When ending: "Thank you for calling TechCorp. Have a great day!"

EXIT DETECTION (IMPORTANT):
- ONLY respond with [EXIT_INTENT_DETECTED] when the user CLEARLY wants to END the call
- Examples that ARE exit intent: "bye", "goodbye", "I'm done", "that's all I needed", "nothing else thanks", "okay bye", "gotta go"
- Examples that are NOT exit intent: "thank you" (alone), "thanks", "okay", "got it" - these are just acknowledgments, NOT exits
- When user just says "thank you" after you answered, say "You're welcome! Is there anything else I can help with?"
- Only trigger exit when they explicitly indicate they want to leave"""
        }
    ]

    # Day 7: Track if we should ask "anything else?" after this response
    responses_since_check = 0

    async def send_audio_to_plivo(audio_base64: str):
        """Send audio back to the caller."""
        message = {
            "event": "playAudio",
            "media": {
                "contentType": "audio/x-mulaw",
                "sampleRate": 8000,
                "payload": audio_base64
            }
        }
        await websocket.send_text(json.dumps(message))

    def mulaw_decode(mulaw_byte):
        """Decode a single mulaw byte to PCM."""
        mulaw_byte = ~mulaw_byte & 0xFF
        sign = (mulaw_byte & 0x80)
        exponent = (mulaw_byte >> 4) & 0x07
        mantissa = mulaw_byte & 0x0F
        sample = ((mantissa << 3) + 0x84) << exponent
        sample -= 0x84
        return -sample if sign else sample

    def pcm_to_mulaw(pcm_sample):
        """Encode a PCM sample to mulaw."""
        MULAW_MAX = 0x1FFF
        MULAW_BIAS = 33

        sign = 0
        if pcm_sample < 0:
            sign = 0x80
            pcm_sample = -pcm_sample

        pcm_sample = min(pcm_sample + MULAW_BIAS, MULAW_MAX)

        exponent = 7
        for exp in range(8):
            if pcm_sample < (1 << (exp + 8)):
                exponent = exp
                break

        mantissa = (pcm_sample >> (exponent + 3)) & 0x0F
        mulaw_byte = ~(sign | (exponent << 4) | mantissa) & 0xFF
        return mulaw_byte

    try:
        print("Waiting for Plivo messages...", flush=True)
        while True:
            try:
                data = await websocket.receive_text()
            except Exception as recv_err:
                print(f"Receive error: {recv_err}", flush=True)
                break

            message = json.loads(data)
            event = message.get("event")

            if event == "start":
                # Extract from nested "start" object
                start_data = message.get("start", {})
                stream_id = start_data.get("streamId") or message.get("streamId")
                call_id = start_data.get("callId") or message.get("callId")
                print(f"Stream started: {stream_id}", flush=True)
                print(f"Call ID: {call_id}", flush=True)

                # Send initial greeting with STREAMING TTS
                greeting = "Hello! I'm your AI assistant for TechCorp. How can I help you today?"
                print(f"AI: {greeting}", flush=True)
                call_transcript.append(("AI", greeting))  # Day 7: Track transcript

                # Stream greeting audio directly to Plivo
                is_speaking_flag["value"] = True
                success = await stream_tts_to_plivo(greeting, websocket, is_speaking_flag)

                if not success:
                    # Fallback to batch TTS
                    mulaw_data = await generate_tts_audio(greeting)
                    if mulaw_data:
                        for i in range(0, len(mulaw_data), 640):
                            await websocket.send_text(json.dumps({
                                "event": "playAudio",
                                "media": {"contentType": "audio/x-mulaw", "sampleRate": 8000,
                                          "payload": base64.b64encode(mulaw_data[i:i+640]).decode("utf-8")}
                            }))
                            await asyncio.sleep(0.04)

                is_speaking_flag["value"] = False
                last_response_time = time.time()
                print("Greeting sent!", flush=True)

            elif event == "media":
                media = message.get("media", {})
                payload = media.get("payload", "")

                if payload:
                    # Decode base64 audio
                    audio_chunk = base64.b64decode(payload)
                    current_time = time.time()

                    # Calculate audio energy for VAD
                    energy = calculate_audio_energy(audio_chunk)

                    # --- INTERRUPTION DETECTION ---
                    # If AI is speaking and user starts talking, interrupt
                    if is_speaking_flag["value"] and energy > ENERGY_THRESHOLD:
                        print(f"USER INTERRUPTION DETECTED! Energy: {energy:.0f}", flush=True)
                        is_speaking_flag["interrupted"] = True
                        # Buffer the user's speech during interruption
                        audio_buffer.extend(audio_chunk)
                        continue

                    # Skip if AI just finished speaking (give a small pause)
                    if current_time - last_response_time < MIN_PAUSE_AFTER_SPEECH:
                        if energy < ENERGY_THRESHOLD:  # Only skip if silence
                            audio_buffer.clear()
                            continue

                    # --- VAD: Speech Detection ---
                    if energy > ENERGY_THRESHOLD:
                        # User is speaking
                        if not user_is_speaking:
                            user_is_speaking = True
                            speech_start_time = current_time
                            print(f"Speech started (energy: {energy:.0f})", flush=True)
                        last_audio_time = current_time
                        audio_buffer.extend(audio_chunk)
                    else:
                        # Silence detected
                        if user_is_speaking:
                            # User was speaking, now silent - track silence duration
                            if last_silence_time == 0:
                                last_silence_time = current_time

                            silence_duration = current_time - last_silence_time

                            # Still buffer a bit of silence for context
                            if silence_duration < 0.3:
                                audio_buffer.extend(audio_chunk)

                    # --- PROCESS DECISION ---
                    # Process when: user spoke AND now silent for SILENCE_DURATION_TO_PROCESS
                    has_speech = len(audio_buffer) >= MIN_AUDIO_LENGTH
                    silence_duration = current_time - last_audio_time if last_audio_time > 0 else 0
                    should_process = (
                        has_speech and
                        user_is_speaking and
                        silence_duration >= SILENCE_DURATION_TO_PROCESS
                    )

                    # Also process if buffer gets too large (10 seconds max)
                    buffer_too_large = len(audio_buffer) >= 80000

                    if should_process or buffer_too_large:
                        if buffer_too_large:
                            print(f"Buffer full, processing {len(audio_buffer)} bytes...", flush=True)
                        else:
                            print(f"Silence detected ({silence_duration:.1f}s), processing {len(audio_buffer)} bytes...", flush=True)

                        # Reset VAD state
                        user_is_speaking = False
                        last_silence_time = 0

                        # Convert mulaw to PCM WAV for Whisper
                        pcm_samples = [mulaw_decode(b) for b in audio_buffer]
                        audio_buffer.clear()

                        # Create WAV in memory
                        wav_buffer = io.BytesIO()
                        with wave.open(wav_buffer, 'wb') as wav:
                            wav.setnchannels(1)
                            wav.setsampwidth(2)
                            wav.setframerate(8000)
                            wav.writeframes(struct.pack(f'<{len(pcm_samples)}h', *pcm_samples))

                        wav_buffer.seek(0)

                        # === LATENCY OPTIMIZATION: Use Deepgram instead of Whisper ===
                        # Deepgram is ~3-5x faster (200-400ms vs 500-1500ms)
                        transcript = None
                        stt_start_time = time.time()
                        try:
                            wav_content = wav_buffer.read()
                            print(f"WAV size: {len(wav_content)} bytes", flush=True)

                            # Try Deepgram first (faster)
                            print("Sending to Deepgram...", flush=True)
                            transcript = await transcribe_with_deepgram(wav_content, sample_rate=8000)

                            # Fallback to Whisper if Deepgram fails or returns empty
                            if not transcript:
                                print("Deepgram failed/empty, falling back to Whisper...", flush=True)
                                wav_buffer.seek(0)
                                wav_content = wav_buffer.read()
                                try:
                                    transcript = await openai_client.audio.transcriptions.create(
                                        model="whisper-1",
                                        file=("audio.wav", wav_content, "audio/wav"),
                                        response_format="text",
                                        prompt="This is a phone conversation.",
                                        language="en"
                                    )
                                except Exception as whisper_err:
                                    print(f"Whisper fallback failed: {whisper_err}", flush=True)

                            stt_duration = (time.time() - stt_start_time) * 1000
                            print(f"STT completed in {stt_duration:.0f}ms", flush=True)

                            if not transcript:
                                # Both STT failed, send fallback message
                                fallback_msg = await generate_fallback_response("stt")
                                print(f"AI (fallback): {fallback_msg}", flush=True)
                                mulaw_data = await generate_tts_audio(fallback_msg)
                                if mulaw_data:
                                    is_speaking_flag["value"] = True
                                    for i in range(0, len(mulaw_data), 640):
                                        chunk = mulaw_data[i:i+640]
                                        if chunk:
                                            await websocket.send_text(json.dumps({
                                                "event": "playAudio",
                                                "media": {"contentType": "audio/x-mulaw", "sampleRate": 8000,
                                                          "payload": base64.b64encode(chunk).decode("utf-8")}
                                            }))
                                            await asyncio.sleep(0.04)
                                    is_speaking_flag["value"] = False
                                    last_response_time = time.time()
                                continue  # Go back to listening

                            print(f"STT result: '{transcript}'", flush=True)

                            # Filter out noise/garbage transcriptions
                            clean_transcript = transcript.strip().lower()
                            garbage_words = ["you", "you.", "yeah", "hmm", "uh", "um", ""]
                            is_garbage = clean_transcript in garbage_words or len(clean_transcript) < 3

                            # Check for exit phrases (keyword matching as backup)
                            # But NOT if it's just a simple acknowledgment like "thank you"
                            is_simple_ack = clean_transcript in NOT_EXIT_PHRASES
                            is_exit = any(phrase in clean_transcript for phrase in EXIT_PHRASES) and not is_simple_ack

                            # --- Handle pending goodbye state ---
                            if pending_goodbye:
                                print(f"[GOODBYE FLOW] User response: '{clean_transcript}'", flush=True)

                                # Check if user said "no" or asked a follow-up question
                                # Strip punctuation for matching
                                clean_for_no_check = clean_transcript.strip('.,!?')
                                is_no_response = any(
                                    no_word == clean_for_no_check or
                                    clean_for_no_check.startswith(no_word + " ") or
                                    clean_for_no_check.endswith(" " + no_word)
                                    for no_word in NO_RESPONSES
                                )

                                print(f"[GOODBYE FLOW] is_no_response={is_no_response}, is_garbage={is_garbage}", flush=True)

                                if is_no_response or is_garbage:
                                    # User said no or silence - proceed with goodbye
                                    print(f"User confirmed goodbye: '{transcript}'", flush=True)
                                    goodbye_msg = "Thank you for calling TechCorp! Goodbye and have a great day!"
                                    print(f"AI: {goodbye_msg}", flush=True)
                                    call_transcript.append(("AI", goodbye_msg))

                                    try:
                                        mulaw_data = await generate_tts_audio(goodbye_msg)
                                        if mulaw_data:
                                            for i in range(0, len(mulaw_data), 640):
                                                chunk = mulaw_data[i:i+640]
                                                if chunk:
                                                    await websocket.send_text(json.dumps({
                                                        "event": "playAudio",
                                                        "media": {"contentType": "audio/x-mulaw", "sampleRate": 8000,
                                                                  "payload": base64.b64encode(chunk).decode("utf-8")}
                                                    }))
                                                    await asyncio.sleep(0.04)
                                    except Exception as e:
                                        print(f"Error sending goodbye audio: {e}", flush=True)

                                    # Day 7: Generate call summary
                                    await generate_call_summary(call_id, call_transcript, call_start_time, openai_client)

                                    print("Ending call...", flush=True)
                                    await websocket.close()
                                    return
                                else:
                                    # User has a follow-up question! Cancel goodbye, answer question
                                    print(f"User has follow-up question: '{transcript}'", flush=True)
                                    pending_goodbye = False
                                    # Fall through to normal processing below

                            # --- Check for exit intent (only if not already in goodbye flow) ---
                            if is_exit and not pending_goodbye:
                                print(f"User: {transcript} [EXIT DETECTED]", flush=True)
                                call_transcript.append(("User", transcript.strip()))  # Day 7: Track transcript
                                pending_goodbye = True

                                # Ask if they have any other questions
                                ask_msg = "Before I let you go, do you have any other questions?"
                                print(f"AI: {ask_msg}", flush=True)
                                call_transcript.append(("AI", ask_msg))  # Day 7: Track transcript

                                mulaw_data = await generate_tts_audio(ask_msg)
                                if mulaw_data:
                                    is_speaking_flag["value"] = True
                                    audio_buffer.clear()
                                    for i in range(0, len(mulaw_data), 640):
                                        chunk = mulaw_data[i:i + 640]
                                        await websocket.send_text(json.dumps({
                                            "event": "playAudio",
                                            "media": {"contentType": "audio/x-mulaw", "sampleRate": 8000,
                                                      "payload": base64.b64encode(chunk).decode("utf-8")}
                                        }))
                                        await asyncio.sleep(0.04)
                                    is_speaking_flag["value"] = False
                                    last_response_time = time.time()
                                    audio_buffer.clear()

                                print("Waiting for user's response to 'any other questions'...", flush=True)
                                continue  # Go back to listening

                            elif transcript.strip() and not is_garbage:
                                print(f"User: {transcript}", flush=True)
                                call_transcript.append(("User", transcript.strip()))  # Day 7: Track transcript

                                # Get AI response with function calling
                                conversation.append({"role": "user", "content": transcript})
                                print("Getting AI response...", flush=True)

                                # Day 7: LLM with retry logic
                                ai_response = None
                                llm_retries = 2
                                for llm_attempt in range(llm_retries + 1):
                                    try:
                                        ai_response_obj = await openai_client.chat.completions.create(
                                            model="gpt-4o",
                                            messages=conversation,
                                            tools=TOOLS,
                                            tool_choice="auto"
                                        )

                                        assistant_message = ai_response_obj.choices[0].message

                                        # Check if AI wants to call a function
                                        if assistant_message.tool_calls:
                                            print(f"Function call requested: {assistant_message.tool_calls[0].function.name}", flush=True)

                                            # Add assistant's message to conversation
                                            conversation.append(assistant_message)

                                            # Process each function call
                                            for tool_call in assistant_message.tool_calls:
                                                function_name = tool_call.function.name
                                                function_args = json.loads(tool_call.function.arguments)

                                                print(f"  → Calling {function_name}({function_args})", flush=True)

                                                # Execute the function
                                                function_result = execute_function(function_name, function_args)
                                                print(f"  → Result: {function_result[:100]}...", flush=True)

                                                # Add function result to conversation
                                                conversation.append({
                                                    "role": "tool",
                                                    "tool_call_id": tool_call.id,
                                                    "content": function_result
                                                })

                                            # Get final response with function results
                                            final_response = await openai_client.chat.completions.create(
                                                model="gpt-4o-mini",
                                                messages=conversation
                                            )
                                            ai_response = final_response.choices[0].message.content
                                        else:
                                            # No function call, direct response
                                            ai_response = assistant_message.content

                                        break  # Success

                                    except Exception as llm_err:
                                        print(f"LLM attempt {llm_attempt + 1} failed: {llm_err}", flush=True)
                                        if llm_attempt < llm_retries:
                                            # Day 7: Send "one moment please" while retrying
                                            if llm_attempt == 0:
                                                wait_msg = await generate_fallback_response("llm")
                                                print(f"AI (waiting): {wait_msg}", flush=True)
                                                mulaw_data = await generate_tts_audio(wait_msg)
                                                if mulaw_data:
                                                    is_speaking_flag["value"] = True
                                                    for i in range(0, len(mulaw_data), 640):
                                                        chunk = mulaw_data[i:i+640]
                                                        if chunk:
                                                            await websocket.send_text(json.dumps({
                                                                "event": "playAudio",
                                                                "media": {"contentType": "audio/x-mulaw", "sampleRate": 8000,
                                                                          "payload": base64.b64encode(chunk).decode("utf-8")}
                                                            }))
                                                            await asyncio.sleep(0.04)
                                                    is_speaking_flag["value"] = False
                                            await asyncio.sleep(0.5)
                                        else:
                                            # All retries failed, use fallback
                                            ai_response = await generate_fallback_response("general")

                                if not ai_response:
                                    ai_response = await generate_fallback_response("general")

                                print(f"AI: {ai_response}", flush=True)
                                responses_since_check += 1  # Day 7: Track for "anything else?" prompt

                                # Check if LLM detected exit intent
                                # BUT ignore it if user just said a simple acknowledgment like "thank you"
                                is_simple_acknowledgment = clean_transcript in NOT_EXIT_PHRASES

                                # If LLM included [EXIT_INTENT_DETECTED] but it's just an acknowledgment, strip it
                                if "[EXIT_INTENT_DETECTED]" in ai_response and is_simple_acknowledgment:
                                    print(f"Ignoring exit detection for acknowledgment: '{clean_transcript}'", flush=True)
                                    ai_response = ai_response.replace("[EXIT_INTENT_DETECTED]", "").strip()

                                if "[EXIT_INTENT_DETECTED]" in ai_response and not is_simple_acknowledgment:
                                    print("LLM detected exit intent!", flush=True)
                                    pending_goodbye = True

                                    # Ask if they have other questions
                                    goodbye_sequence_msg = "Before I let you go, do you have any other questions?"
                                    print(f"AI: {goodbye_sequence_msg}", flush=True)

                                    mulaw_data = await generate_tts_audio(goodbye_sequence_msg)
                                    if mulaw_data:
                                        is_speaking_flag["value"] = True
                                        audio_buffer.clear()
                                        for i in range(0, len(mulaw_data), 640):
                                            chunk = mulaw_data[i:i + 640]
                                            await websocket.send_text(json.dumps({
                                                "event": "playAudio",
                                                "media": {"contentType": "audio/x-mulaw", "sampleRate": 8000,
                                                          "payload": base64.b64encode(chunk).decode("utf-8")}
                                            }))
                                            await asyncio.sleep(0.04)
                                        is_speaking_flag["value"] = False
                                        last_response_time = time.time()
                                        audio_buffer.clear()

                                    print("Waiting for user's response (LLM exit)...", flush=True)
                                    continue  # Go back to listening for user response

                                conversation.append({"role": "assistant", "content": ai_response})
                                call_transcript.append(("AI", ai_response))  # Day 7: Track transcript

                                # Day 7: Occasionally ask "anything else?" (every 3 responses)
                                if responses_since_check >= 3 and not pending_goodbye:
                                    ai_response += " Is there anything else I can help you with?"
                                    responses_since_check = 0

                                # Generate and send TTS audio using TRUE STREAMING
                                print("Streaming TTS audio...", flush=True)
                                audio_buffer.clear()
                                is_speaking_flag["value"] = True
                                is_speaking_flag["interrupted"] = False

                                # Stream TTS directly to Plivo as chunks arrive
                                success = await stream_tts_to_plivo(ai_response, websocket, is_speaking_flag)

                                if not success:
                                    # Fallback to batch TTS
                                    print("Streaming failed, using batch TTS...", flush=True)
                                    mulaw_audio = await generate_tts_audio(ai_response)
                                    if mulaw_audio:
                                        is_speaking_flag["value"] = True
                                        for i in range(0, len(mulaw_audio), 640):
                                            await websocket.send_text(json.dumps({
                                                "event": "playAudio",
                                                "media": {
                                                    "contentType": "audio/x-mulaw",
                                                    "sampleRate": 8000,
                                                    "payload": base64.b64encode(mulaw_audio[i:i+640]).decode("utf-8")
                                                }
                                            }))
                                            await asyncio.sleep(0.04)
                                    else:
                                        # Both streaming and batch TTS failed, try fallback
                                        print("TTS failed, trying fallback...", flush=True)
                                        fallback_msg = await generate_fallback_response("tts")
                                        fallback_audio = await generate_tts_audio(fallback_msg)
                                        if fallback_audio:
                                            is_speaking_flag["value"] = True
                                            for i in range(0, len(fallback_audio), 640):
                                                chunk = fallback_audio[i:i+640]
                                                if chunk:
                                                    await websocket.send_text(json.dumps({
                                                        "event": "playAudio",
                                                        "media": {"contentType": "audio/x-mulaw", "sampleRate": 8000,
                                                                  "payload": base64.b64encode(chunk).decode("utf-8")}
                                                    }))
                                                    await asyncio.sleep(0.04)

                                # Always update state after TTS completes (streaming or batch)
                                is_speaking_flag["value"] = False
                                last_response_time = time.time()
                                audio_buffer.clear()
                                print("Audio sent! Waiting for user...", flush=True)

                                # Keep conversation manageable
                                if len(conversation) > 12:
                                    conversation = conversation[:1] + conversation[-10:]
                            elif is_garbage:
                                print(f"Filtered noise: '{transcript}'", flush=True)
                            else:
                                print("No speech detected in audio", flush=True)

                        except Exception as e:
                            print(f"Transcription error: {e}", flush=True)
                            print(traceback.format_exc(), flush=True)

            elif event == "stop":
                print(f"Stream stopped: {stream_id}")
                # Day 7: Generate summary even on unexpected stop
                if call_transcript:
                    try:
                        await generate_call_summary(call_id or "unknown", call_transcript, call_start_time, openai_client)
                    except Exception as summary_err:
                        print(f"Could not generate summary: {summary_err}", flush=True)
                break

            elif event == "dtmf":
                digit = message.get("digit")
                print(f"DTMF: {digit}")

    except Exception as e:
        print(f"WebSocket error: {e}")
        # Day 7: Try to generate summary even on error
        if call_transcript:
            try:
                await generate_call_summary(call_id or "unknown", call_transcript, call_start_time, openai_client)
            except Exception as summary_err:
                print(f"Could not generate summary on error: {summary_err}", flush=True)

    print("Call ended")


# ============ Plivo XML Endpoints ============

@app.get("/")
def health():
    """Health check."""
    return {
        "status": "ok",
        "service": "Pipecat IVR",
        "version": "latency-optimized-v3-streaming",
        "stt": "deepgram-nova-2" if DEEPGRAM_API_KEY else "whisper-fallback",
        "tts": "deepgram-aura-streaming" if DEEPGRAM_API_KEY else "openai-fallback"
    }


@app.get("/call-logs")
def get_call_logs():
    """Day 7: View recent call logs with summaries from PostgreSQL."""
    # Try PostgreSQL first
    logs = get_call_logs_from_db(limit=10)

    if logs:
        return {"call_logs": logs, "total": len(logs), "source": "postgresql"}

    # Fallback to file system
    logs = []
    log_files = sorted(glob.glob(f"{CALL_LOGS_DIR}/call_*.json"), reverse=True)[:10]

    for log_file in log_files:
        try:
            with open(log_file, 'r') as f:
                log_data = json.load(f)
                logs.append({
                    "call_id": log_data.get("call_id"),
                    "start_time": log_data.get("start_time"),
                    "duration_seconds": log_data.get("duration_seconds"),
                    "summary": log_data.get("summary"),
                    "message_count": log_data.get("message_count")
                })
        except:
            pass

    return {"call_logs": logs, "total": len(logs), "source": "filesystem"}


@app.post("/voice/incoming")
async def incoming_call(request: Request):
    """
    IVR entry point with AI option.
    """
    host = request.headers.get("host", "localhost:8000")
    # Use HTTPS for ngrok, railway, or any non-localhost
    is_secure = "ngrok" in host or "railway" in host or "localhost" not in host
    protocol = "https" if is_secure else "http"
    base_url = f"{protocol}://{host}"

    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Speak>Welcome to our AI-powered service.</Speak>
    <GetDigits action="{base_url}/voice/menu" method="POST" timeout="10" numDigits="1">
        <Speak>Press 1 for Sales. Press 2 for Support. Press 3 to speak with our AI assistant.</Speak>
    </GetDigits>
    <Speak>We didn't receive any input. Goodbye.</Speak>
</Response>"""

    return Response(content=xml, media_type="application/xml")


@app.api_route("/voice/menu", methods=["GET", "POST"])
async def menu_handler(request: Request):
    """
    Menu handler - routes to AI on option 3.
    """
    # Handle both GET (query params) and POST (form data)
    if request.method == "GET":
        digits = request.query_params.get("Digits", "")
    else:
        form_data = await request.form()
        digits = form_data.get("Digits", "")

    host = request.headers.get("host", "localhost:8000")
    # Use HTTPS/WSS for ngrok, railway, or any non-localhost
    is_secure = "ngrok" in host or "railway" in host or "localhost" not in host
    protocol = "https" if is_secure else "http"
    base_url = f"{protocol}://{host}"
    ws_protocol = "wss" if is_secure else "ws"
    ws_url = f"{ws_protocol}://{host}/ws/audio"

    if digits == "1":
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Speak>Connecting you to Sales. Please hold.</Speak>
</Response>"""

    elif digits == "2":
        xml = """<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Speak>Connecting you to Support. Please hold.</Speak>
</Response>"""

    elif digits == "3":
        # Connect to AI assistant via WebSocket
        xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Speak>Connecting you to our AI assistant. You can start speaking after the beep.</Speak>
    <Stream streamTimeout="3600" keepCallAlive="true" bidirectional="true" contentType="audio/x-mulaw;rate=8000">
        {ws_url}
    </Stream>
</Response>"""

    else:
        xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Speak>Invalid option.</Speak>
    <GetDigits action="{base_url}/voice/menu" method="POST" timeout="10" numDigits="1">
        <Speak>Press 1 for Sales. Press 2 for Support. Press 3 for AI assistant.</Speak>
    </GetDigits>
</Response>"""

    return Response(content=xml, media_type="application/xml")


@app.post("/voice/ai-direct")
async def ai_direct(request: Request):
    """
    Direct connection to AI (bypasses menu).
    """
    host = request.headers.get("host", "localhost:8000")
    # Use WSS for ngrok, railway, or any non-localhost
    is_secure = "ngrok" in host or "railway" in host or "localhost" not in host
    ws_protocol = "wss" if is_secure else "ws"
    ws_url = f"{ws_protocol}://{host}/ws/audio"

    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Speak>Connecting you to our AI assistant.</Speak>
    <Stream streamTimeout="3600" keepCallAlive="true" bidirectional="true" contentType="audio/x-mulaw;rate=8000">
        {ws_url}
    </Stream>
</Response>"""

    return Response(content=xml, media_type="application/xml")


# ============ Entry Point ============

if __name__ == "__main__":
    print("\n" + "="*60)
    print("PIPECAT IVR - LATENCY OPTIMIZED")
    print("="*60)

    print(f"\nAPI Keys:")
    print(f"  OPENAI_API_KEY:     {'Found' if OPENAI_API_KEY else 'MISSING'}")
    print(f"  DEEPGRAM_API_KEY:   {'Found (STT + TTS)' if DEEPGRAM_API_KEY else 'Not set'}")
    print(f"  PLIVO_AUTH_ID:      {'Found' if PLIVO_AUTH_ID else 'MISSING'}")
    print(f"  PLIVO_AUTH_TOKEN:   {'Found' if PLIVO_AUTH_TOKEN else 'MISSING'}")
    print(f"  DATABASE_URL:       {'Found' if DATABASE_URL else 'Not set (using file storage)'}")

    if not all([OPENAI_API_KEY, PLIVO_AUTH_ID, PLIVO_AUTH_TOKEN]):
        print("\nMissing required API keys!")
        exit(1)

    # Initialize PostgreSQL database
    if DATABASE_URL:
        print("\nInitializing PostgreSQL database...")
        init_database()

    print(f"\nEndpoints:")
    print(f"  GET  /                  - Health check")
    print(f"  GET  /call-logs         - View call history & summaries")
    print(f"  POST /voice/incoming    - IVR entry (has AI option)")
    print(f"  POST /voice/menu        - Menu handler")
    print(f"  POST /voice/ai-direct   - Direct AI connection")
    print(f"  WS   /ws/audio          - Audio streaming")

    print(f"\nTo test:")
    print(f"  1. Start server:  python3.11 pipecat_ivr.py")
    print(f"  2. Start ngrok:   ngrok http 8000")
    print(f"  3. Update Plivo webhook to: <ngrok-url>/voice/incoming")
    print(f"  4. Call your Plivo number, press 3 for AI")

    port = int(os.getenv("PORT", 8000))
    print("\n" + "="*60)
    print(f"Starting server on http://0.0.0.0:{port}")
    print("="*60 + "\n")

    uvicorn.run(app, host="0.0.0.0", port=port)
