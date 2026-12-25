import io

import httpx
import openai

from app.core.app_logger import get_logger

logger = get_logger(__name__)


class WhisperSTTService:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    async def health(self) -> None:
        """Raise if Whisper ASR is unreachable or its model is not ready."""
        async with httpx.AsyncClient() as client:
            r = await client.get(f"{self.base_url}/health", timeout=5.0)
            r.raise_for_status()

    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        mime_type: str = "audio/wav",
        *,
        language: str,
    ) -> str:
        """Send audio to Whisper ASR and return the transcribed text.

        Compatible with onerahmet/openai-whisper-asr-webservice which exposes
        POST /asr?output=json&language=<code> (not the OpenAI /v1/audio/transcriptions path).
        """
        async with httpx.AsyncClient() as client:
            logger.debug(
                "[stt] POST /asr — %d bytes, filename=%s lang=%s",
                len(audio_bytes),
                filename,
                language,
            )
            response = await client.post(
                f"{self.base_url}/asr",
                params={"output": "json", "language": language, "task": "transcribe"},
                files={"audio_file": (filename, audio_bytes, mime_type)},
                timeout=60.0,
            )
            logger.debug("[stt] Response status: %s", response.status_code)
            if response.status_code >= 400:
                # Header-only/short MediaRecorder blobs make Whisper reject
                # the upload with 400 ("Could not read ... End of file").
                # Surface that as a client error instead of crashing to 500.
                detail = (response.text or "").strip()[:300] or "undecodable audio"
                logger.warning(
                    "[stt] Whisper rejected upload status=%s detail=%r",
                    response.status_code,
                    detail,
                )
                if response.status_code < 500:
                    raise ValueError(f"Whisper rejected audio ({response.status_code}): {detail}")
                raise RuntimeError(f"Whisper unavailable ({response.status_code}): {detail}")
            data = response.json()
            # Response: {"text": "...", ...}
            text = data.get("text", "").strip()
            logger.info("[stt] Transcribed: %r", text)
            return text


class OpenAISTTService:
    def __init__(self, api_key: str, model: str) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("STT_PROVIDER=openai requires OPENAI_STT_MODEL to be set")
        self._client = openai.AsyncOpenAI(api_key=api_key)
        self.model = model.strip()

    async def health(self) -> None:
        """Raise if OpenAI STT is unreachable (lightweight models list call)."""
        await self._client.models.list()

    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
        mime_type: str = "audio/wav",
        *,
        language: str,
    ) -> str:
        """Transcribe a completed recording in the owning plan's language."""
        audio_file = (filename, io.BytesIO(audio_bytes), mime_type)
        response = await self._client.audio.transcriptions.create(
            model=self.model,
            file=audio_file,
            timeout=60.0,
            languages=[language],
        )
        text = response.text.strip()
        logger.info(
            "[stt-openai] Transcribed model=%s lang=%s: %r",
            self.model,
            language,
            text,
        )
        return text
