import json
import asyncio
import os
import re
import tempfile
import wave
from collections import Counter
from channels.generic.websocket import AsyncWebsocketConsumer
import numpy as np

try:
    import mlx_whisper
    HAS_MLX = True
except ImportError:
    HAS_MLX = False


# ── Stop words — never added to vocabulary ──────────────────────────────────
STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "it", "its", "be", "was", "are",
    "were", "been", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can", "i",
    "you", "he", "she", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "our", "their", "this", "that", "these", "those",
    "so", "if", "as", "not", "no", "yes", "also", "just", "about",
    "into", "than", "then", "when", "what", "how", "who", "which",
}


class AudioConsumer(AsyncWebsocketConsumer):

    # ── VAD config ──────────────────────────────────────────────────────────
    INPUT_SAMPLE_RATE     = 48000
    TARGET_SAMPLE_RATE    = 16000
    SILENCE_THRESHOLD     = 1500
    SILENCE_FRAMES_NEEDED = 260
    MIN_SPEECH_FRAMES     = 185
    MAX_SPEECH_FRAMES     = (48000 * 15) // 128
    MIN_SAMPLES_16K       = 16000

    # Vocab: keep top N terms in the dynamic prompt
    MAX_VOCAB_TERMS       = 30

    HALLUCINATION_PATTERNS = {
        "you", "thank you", "thank you.", "thank you for watching",
        "thank you for watching.", "thanks for watching",
        "please subscribe", ".", "...",
    }

    async def connect(self):
        await self.accept()
        print("✅ WebSocket connected")
        self._reset_state()

    def _reset_state(self):
        self.speech_frames      = []
        self.silence_count      = 0
        self.is_speaking        = False
        self.detected_lang      = None

        # Rolling context: last 3 raw transcripts for Whisper continuity
        self.transcript_history: list[str] = []

        # Dynamic vocabulary: word → frequency count across all utterances
        # High-frequency domain terms naturally float to the top
        self.vocab: Counter = Counter()

    async def disconnect(self, close_code):
        print(f"❌ Disconnected ({close_code})")
        self._reset_state()

    # ────────────────────────────────────────────────────────────────────────
    async def receive(self, text_data=None, bytes_data=None):
        if not bytes_data or not HAS_MLX:
            return

        frame = np.frombuffer(bytes_data, dtype=np.int16)
        rms   = int(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))

        if rms >= self.SILENCE_THRESHOLD:
            self.is_speaking   = True
            self.silence_count = 0
            self.speech_frames.append(frame)

            if len(self.speech_frames) >= self.MAX_SPEECH_FRAMES:
                print("⚠️  Max length — force flushing")
                await self._flush()
        else:
            if self.is_speaking:
                self.silence_count += 1
                self.speech_frames.append(frame)

                if self.silence_count >= self.SILENCE_FRAMES_NEEDED:
                    if len(self.speech_frames) >= self.MIN_SPEECH_FRAMES:
                        await self._flush()
                    else:
                        print("⚡ Too short — discarding")
                    self._reset_state()

    # ────────────────────────────────────────────────────────────────────────
    async def _flush(self):
        wav_path = None
        try:
            pcm_int16 = np.concatenate(self.speech_frames)
            pcm_float = pcm_int16.astype(np.float32) / 32768.0

            # Normalise amplitude
            peak = np.abs(pcm_float).max()
            if peak > 0:
                pcm_float = pcm_float * (0.9 / peak)

            resampled = self._resample(pcm_float)
            resampled = self._pre_emphasis(resampled)

            if len(resampled) < self.MIN_SAMPLES_16K:
                print(f"⚡ Too short ({len(resampled)} samples) — discarding")
                return

            energy = float(np.abs(resampled).mean())
            if energy < 0.004:
                print(f"⚡ Energy too low ({energy:.4f}) — discarding")
                return

            wav_fd, wav_path = tempfile.mkstemp(suffix=".wav")
            os.close(wav_fd)
            with wave.open(wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self.TARGET_SAMPLE_RATE)
                wf.writeframes((resampled * 32768).astype(np.int16).tobytes())

            duration_s = len(resampled) / self.TARGET_SAMPLE_RATE
            print(f"🎙️  Transcribing {duration_s:.1f}s | vocab={len(self.vocab)} terms")

            prompt = self._build_prompt()
            print(f"📝 Prompt: {prompt}")

            loop   = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: mlx_whisper.transcribe(
                    wav_path,
                    path_or_hf_repo="mlx-community/whisper-large-v3-mlx",
                    temperature=0.0,
                    # beam_size=5,
                    condition_on_previous_text=True,
                    initial_prompt=prompt,
                    fp16=True,
                    language=self.detected_lang or None,
                    word_timestamps=True,
                )
            )

            text = result.get("text", "").strip()

            if not text:
                print("⚠️  Empty transcript — skipping")
                return

            if text.lower().rstrip(".…! ") in self.HALLUCINATION_PATTERNS:
                print(f"🚫 Hallucination: '{text}' — discarding")
                return

            if len(text.split()) < 2 and duration_s < 1.5:
                print(f"⚡ Single word in short clip — discarding")
                return

            segments = result.get("segments", [])
            if segments:
                avg_no_speech = sum(
                    s.get("no_speech_prob", 0) for s in segments
                ) / len(segments)
                if avg_no_speech > 0.6:
                    print(f"🚫 no_speech_prob={avg_no_speech:.2f} — discarding")
                    return

            if not self.detected_lang:
                self.detected_lang = result.get("language", "en")
                print(f"🌐 Language locked: {self.detected_lang}")

            # ── Update dynamic vocab and context from confirmed transcript ──
            self._update_vocab(text)
            self.transcript_history.append(text)
            if len(self.transcript_history) > 3:
                self.transcript_history.pop(0)

            print(f"✅ '{text}'")
            await self.send(text_data=json.dumps({
                "text": text,
                "language": self.detected_lang,
                "final": True,
            }))

        except Exception as e:
            print(f"❌ Transcription error: {e}")

        finally:
            if wav_path and os.path.exists(wav_path):
                os.remove(wav_path)

    # ────────────────────────────────────────────────────────────────────────
    def _update_vocab(self, text: str):
        """
        Extract meaningful tokens from a confirmed transcript and add them
        to the dynamic vocabulary counter.

        Rules:
        - Strip punctuation, lowercase for stop-word check
        - Skip stop words and single characters
        - Preserve original casing for the prompt (NDA stays NDA)
        - Boost weight of ALL-CAPS tokens (abbreviations like NDA, MOU)
          since these are the hardest for Whisper and most valuable to reinforce
        """
        # Tokenise — keep original case
        tokens = re.findall(r"[A-Za-z'-]+", text)

        for token in tokens:
            lower = token.lower()

            if lower in STOP_WORDS:
                continue
            if len(token) < 2:
                continue

            # Abbreviations (ALL CAPS, 2-6 chars) get triple weight
            # because they're the most likely to be misheard
            if token.isupper() and 2 <= len(token) <= 6:
                self.vocab[token] += 3
            else:
                self.vocab[token] += 1

    def _build_prompt(self) -> str:
        """
        Build the Whisper initial_prompt dynamically from:

        1. Top-N domain terms extracted from the user's own speech so far
           (frequency-ranked, so terms the user repeats rise to the top)
        2. Last 3 raw transcripts for sentence-level continuity

        On the very first utterance the vocab is empty so we send a minimal
        neutral prompt. By the second utterance Whisper already has context.
        """
        parts = []

        # Part 1: dynamic vocabulary
        if self.vocab:
            top_terms = [
                term for term, _ in self.vocab.most_common(self.MAX_VOCAB_TERMS)
            ]
            parts.append("Terms: " + ", ".join(top_terms) + ".")

        # Part 2: rolling transcript context
        if self.transcript_history:
            parts.append("Previous: " + " ".join(self.transcript_history))

        # Fallback on very first utterance — neutral, no domain assumptions
        if not parts:
            return "Dictation."

        return " ".join(parts)

    # ────────────────────────────────────────────────────────────────────────
    def _pre_emphasis(self, audio: np.ndarray, coeff: float = 0.97) -> np.ndarray:
        return np.append(
            audio[0], audio[1:] - coeff * audio[:-1]
        ).astype(np.float32)

    def _resample(self, audio: np.ndarray) -> np.ndarray:
        orig_len   = len(audio)
        target_len = int(orig_len * self.TARGET_SAMPLE_RATE / self.INPUT_SAMPLE_RATE)
        if target_len <= 0:
            return audio
        return np.interp(
            np.linspace(0, orig_len, target_len),
            np.arange(orig_len),
            audio,
        ).astype(np.float32)