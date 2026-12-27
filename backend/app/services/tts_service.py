import hashlib
import json
import os
import time

import httpx
import openai

from app.core.app_logger import get_logger
from app.schemas.tts_stt import CLOUD_TTS_VOICES
from app.services.gemini_tts_service import GeminiTTSService
from app.services.openai_realtime_tts import synthesize_realtime
from app.services.prompts.speech import build_realtime_reading_instructions

logger = get_logger(__name__)

_OPENAI_REALTIME_VOICES = frozenset(
    {"alloy", "ash", "ballad", "cedar", "coral", "echo", "marin", "sage", "shimmer", "verse"}
)


def get_local_tts_speed() -> float:
    """Live local-TTS speed from TTS_SPEED_FILE (default 0.7, clamped 0.7-1.5).

    Re-read on every synthesis so editing the mounted file on the host
    changes the next clip without rebuilding or restarting the backend.
    The 0.7 floor matches Supertonic's own validation minimum.
    """
    path = os.environ.get("TTS_SPEED_FILE", "/app/tts-speed.txt")
    try:
        with open(path, encoding="utf-8") as fh:
            value = float(fh.read().strip())
    except (OSError, ValueError):
        return 0.7
    return min(1.5, max(0.7, value))


import re as _re

_SENTENCE_END = _re.compile(r"(?<=[.!?])\s+(?=[A-ZÅÄÖ\"'“])")


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences, keeping each chunk speakable on its own."""
    cleaned = " ".join(text.split())
    parts = [p.strip() for p in _SENTENCE_END.split(cleaned) if p.strip()]
    return parts or [cleaned]


def _trim_silence(samples: list[int], rate: int) -> list[int]:
    """Drop leading/trailing near-silence, keeping a small natural pad."""
    threshold = 300
    pad = int(rate * 0.05)
    first = next((i for i, s in enumerate(samples) if abs(s) >= threshold), None)
    last = next(
        (i for i in range(len(samples) - 1, -1, -1) if abs(samples[i]) >= threshold),
        None,
    )
    if first is None or last is None:
        return samples
    return samples[max(0, first - pad) : min(len(samples), last + pad + 1)]


def _join_wavs(parts: list[bytes]) -> bytes:
    """Trim and join per-sentence WAVs with a fixed 0.35s pause."""
    import io
    import struct
    import wave

    gap_frames = int(44100 * 0.35)
    joined: list[int] = []
    rate = 44100
    for idx, part in enumerate(parts):
        with wave.open(io.BytesIO(part), "rb") as wav:
            rate = wav.getframerate()
            raw = wav.readframes(wav.getnframes())
            ch = wav.getnchannels()
            sw = wav.getsampwidth()
        if sw != 2:
            raise ValueError("expected 16-bit PCM wav")
        samples = list(struct.unpack("<" + "h" * (len(raw) // 2), raw))
        if ch > 1:
            samples = samples[::ch]
        trimmed = _trim_silence(samples, rate)
        if idx > 0:
            joined.extend([0] * int(rate * 0.35))
        joined.extend(trimmed)
    out = io.BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(struct.pack("<" + "h" * len(joined), *joined))
    return out.getvalue()


def get_tts_audio_format(service: object) -> tuple[str, str]:
    """Return the file extension and MIME type of the selected adapter's output."""
    if isinstance(service, (GeminiTTSService, OpenAITTSService)):
        return "wav", "audio/wav"
    return "mp3", "audio/mpeg"


class KokoroTTSService:
    def __init__(self, base_url: str, voice: str) -> None:
        self.base_url = base_url
        self.voice = voice

    def get_cache_key(
        self,
        text: str,
        voice: str | None = None,
        language: str | None = None,
        speed: float | None = None,
    ) -> str:
        identity = {
            "text": text,
            "locale": language,
            "provider": "local",
            "model": "supertonic-3",
            "voice": voice or self.voice,
            "speed": get_local_tts_speed() if speed is None else speed,
            "format": "mp3",
        }
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    async def health(self) -> None:
        """Raise if the local TTS server is unreachable.

        Supertonic has no /v1/models route; /v1/styles proves the server and
        loaded model are up. Fall back to /v1/models for Kokoro-FastAPI.
        """
        async with httpx.AsyncClient() as client:
            r = await client.get(f"{self.base_url}/v1/styles", timeout=5.0)
            if r.status_code == 404:
                r = await client.get(f"{self.base_url}/v1/models", timeout=5.0)
            r.raise_for_status()

    async def synthesize(
        self,
        text: str,
        voice: str | None = None,
        language: str | None = None,
        speed: float | None = None,
    ) -> bytes:
        """Call a local OpenAI-compatible TTS server and return MP3 audio bytes.

        Local patch: speaks Supertonic 3 (`supertonic serve`) instead of
        Kokoro-FastAPI. Supertonic needs an explicit language code and only
        emits WAV -- so request WAV (speed from the live speed file) and
        transcode to MP3 with lameenc.

        Supertonic at low speeds inserts long stochastic silence holes when
        synthesizing multi-sentence text in one call, so split into
        sentences, synthesize each, trim padding silence, and join with a
        fixed pause. Falls back to whole-text synthesis on any failure.
        """
        lang = (language or "sv").split("-")[0].lower() or "sv"
        if lang not in {
            "en", "ko", "ja", "ar", "bg", "cs", "da", "de", "el", "es", "et",
            "fi", "fr", "hi", "hr", "hu", "id", "it", "lt", "lv", "nl", "pl",
            "pt", "ro", "ru", "sk", "sl", "sv", "tr", "uk", "vi",
        }:
            lang = "na"
        eff_speed = min(
            1.5, max(0.7, get_local_tts_speed() if speed is None else speed)
        )
        eff_voice = voice or self.voice

        async with httpx.AsyncClient() as client:

            async def _synth_one(chunk: str) -> bytes:
                resp = await client.post(
                    f"{self.base_url}/v1/audio/speech",
                    json={
                        "model": "supertonic-3",
                        "input": chunk,
                        "voice": eff_voice,
                        "lang": lang,
                        "speed": eff_speed,
                        "response_format": "wav",
                    },
                    timeout=60.0,
                )
                resp.raise_for_status()
                return resp.content

            sentences = _split_sentences(text)
            wav_bytes: bytes | None = None
            if len(sentences) > 1:
                try:
                    parts = []
                    for sentence in sentences:
                        parts.append(await _synth_one(sentence))
                    wav_bytes = _join_wavs(parts)
                except Exception:
                    wav_bytes = None
            if wav_bytes is None:
                wav_bytes = await _synth_one(text)

        import io
        import wave

        with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
            rate = wav.getframerate()
            frames = wav.readframes(wav.getnframes())

        import lameenc

        encoder = lameenc.Encoder()
        encoder.set_bit_rate(128)
        encoder.set_in_sample_rate(rate)
        encoder.set_channels(1)
        encoder.set_quality(2)
        return bytes(encoder.encode(frames)) + bytes(encoder.flush())


class OpenAITTSService:
    def __init__(
        self,
        api_key: str,
        model: str,
        voice: str,
        speed: float = 1.0,
        timeout: float | None = None,
        *,
        female_voice: str = "marin",
        male_voice: str = "cedar",
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("TTS_PROVIDER=openai requires OPENAI_TTS_MODEL to be set")
        self.model = model.strip()
        if not isinstance(voice, str) or voice not in CLOUD_TTS_VOICES:
            raise ValueError("OpenAI TTS voice must be female or male")
        if (
            isinstance(speed, bool)
            or not isinstance(speed, (float, int))
            or not 0.25 <= speed <= 1.5
        ):
            raise ValueError("OpenAI TTS Realtime speed must be between 0.25 and 1.5")
        for name, value in (("female_voice", female_voice), ("male_voice", male_voice)):
            if not isinstance(value, str) or value.strip() not in _OPENAI_REALTIME_VOICES:
                raise ValueError(f"OpenAI TTS {name} is not supported by {self.model}")
        self._client = openai.AsyncOpenAI(api_key=api_key)
        self.voice = voice
        self.female_voice = female_voice.strip()
        self.male_voice = male_voice.strip()
        self.speed = speed
        self.timeout = timeout

    def _resolve_voice(self, voice: str | None) -> str:
        selected = self.voice if voice is None else voice
        if not isinstance(selected, str) or selected not in CLOUD_TTS_VOICES:
            raise ValueError("OpenAI TTS voice must be female or male")
        return self.female_voice if selected == "female" else self.male_voice

    async def health(self) -> None:
        """Raise if OpenAI TTS is unreachable (lightweight models list call)."""
        await self._client.models.list()

    def get_cache_key(
        self, text: str, voice: str | None = None, language: str | None = None
    ) -> str:
        identity = {
            "text": text,
            "locale": language,
            "provider": "openai",
            "model": self.model,
            "voice": self._resolve_voice(voice),
            "speed": self.speed,
            "format": get_tts_audio_format(self)[0],
            "instructions": build_realtime_reading_instructions(text.strip(), language),
        }
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    async def synthesize(
        self, text: str, voice: str | None = None, language: str | None = None
    ) -> bytes:
        """Read the supplied script over Realtime and return complete WAV audio."""
        text = text.strip()
        if not text:
            logger.warning("[tts-openai] Empty text received for synthesis")
            return b""

        req_voice = self._resolve_voice(voice)
        input_len = len(text)
        start_t = time.perf_counter()
        logger.info(
            "[tts-openai] request_start model=%s voice=%s chars=%d",
            self.model,
            req_voice,
            input_len,
        )
        audio, request_id = await synthesize_realtime(
            client=self._client,
            model=self.model,
            voice=req_voice,
            speed=self.speed,
            instructions=build_realtime_reading_instructions(text, language),
            timeout=self.timeout,
        )
        elapsed_ms = (time.perf_counter() - start_t) * 1000
        logger.info(
            "[tts-openai] request_ok model=%s voice=%s chars=%d bytes=%d ms=%.1f request_id=%s",
            self.model,
            req_voice,
            input_len,
            len(audio),
            round(elapsed_ms, 1),
            request_id,
        )
        return audio
