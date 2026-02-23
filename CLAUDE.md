# CLAUDE.md

## Project Overview

Latency-optimized Voice AI IVR system. Connects Plivo phone calls to an AI voice bot via WebSocket with Deepgram STT/TTS and OpenAI GPT-4o.

**Deployed on**: Railway (24/7)
**Railway Project**: voice-latency

## Architecture

```
Phone Call → Plivo → WebSocket (mulaw 8kHz) → Deepgram STT → GPT-4o → Deepgram TTS → Audio back
```

Key design: True streaming TTS — audio chunks are sent to the caller as they arrive from Deepgram (~150ms to first audio), not waiting for full generation.

## Files

```
pipecat_ivr.py      # Entire application (FastAPI + WebSocket + AI pipeline)
Dockerfile          # Python 3.11-slim with ffmpeg
railway.toml        # Railway deployment config
requirements.txt    # Python dependencies
.env                # API keys (not in git)
```

## Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | Health check |
| `/call-logs` | GET | View call history with AI summaries |
| `/voice/incoming` | POST | Plivo webhook - IVR entry point |
| `/voice/menu` | GET/POST | Plivo webhook - menu handler |
| `/voice/ai-direct` | POST | Direct AI connection (bypasses menu) |
| `/ws/audio` | WebSocket | Real-time audio streaming |

## Commands

```bash
# Run locally (requires Python 3.11+)
python3.11 pipecat_ivr.py

# Deploy to Railway
railway up

# View logs
railway logs
```

## Environment Variables

```
OPENAI_API_KEY=xxx       # GPT-4o LLM + fallback STT/TTS
DEEPGRAM_API_KEY=xxx     # Nova-2 STT + Aura TTS (primary, streaming)
PLIVO_AUTH_ID=xxx        # Telephony
PLIVO_AUTH_TOKEN=xxx
DATABASE_URL=xxx         # PostgreSQL for call logs (Railway provides this)
```

## Latency Optimizations

1. **Deepgram Nova-2 STT** (~100-200ms) instead of OpenAI Whisper (~500-1500ms)
2. **Deepgram Aura streaming TTS** (~150ms first chunk) — chunks sent as they arrive
3. **AsyncOpenAI client** — non-blocking LLM calls
4. **Persistent httpx connection pooling** — reuses TCP+TLS connections across API calls
5. **Reduced silence detection** (0.8s threshold)
6. **Direct mulaw 8kHz output** — no format conversion needed for Plivo
7. **Real interruption handling** — TTS stops mid-stream when caller speaks, audio is buffered not discarded

## AI Capabilities (Function Calling)

- `search_knowledge` — business hours, pricing, policies, FAQs
- `lookup_order` — check order status by ID
- `schedule_callback` — schedule callback from sales/support/billing

## Tech Stack

| Component | Technology |
|-----------|------------|
| Telephony | Plivo |
| STT | Deepgram Nova-2 (primary), OpenAI Whisper (fallback) |
| LLM | GPT-4o (first turn), GPT-4o-mini (follow-ups) |
| TTS | Deepgram Aura streaming (primary), OpenAI TTS (fallback) |
| Web Server | FastAPI + Uvicorn |
| Database | PostgreSQL (Railway) |
| HTTP Client | httpx with connection pooling |
| Hosting | Railway |
| Audio Format | mulaw 8kHz |
