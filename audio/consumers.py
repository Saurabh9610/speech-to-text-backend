# import json
# import asyncio
# import os
# import re
# import tempfile
# import wave
# from collections import Counter
# from channels.generic.websocket import AsyncWebsocketConsumer
# import numpy as np

# try:
#     import mlx_whisper
#     HAS_MLX = True
# except ImportError:
#     HAS_MLX = False


# # ── Stop words — never added to vocabulary ──────────────────────────────────
# STOP_WORDS = {
#     "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
#     "of", "with", "by", "from", "is", "it", "its", "be", "was", "are",
#     "were", "been", "have", "has", "had", "do", "does", "did", "will",
#     "would", "could", "should", "may", "might", "shall", "can", "i",
#     "you", "he", "she", "we", "they", "me", "him", "her", "us", "them",
#     "my", "your", "his", "our", "their", "this", "that", "these", "those",
#     "so", "if", "as", "not", "no", "yes", "also", "just", "about",
#     "into", "than", "then", "when", "what", "how", "who", "which",
# }


# class AudioConsumer(AsyncWebsocketConsumer):

#     # ── VAD config ──────────────────────────────────────────────────────────
#     INPUT_SAMPLE_RATE     = 48000
#     TARGET_SAMPLE_RATE    = 16000
#     SILENCE_THRESHOLD     = 1500
#     SILENCE_FRAMES_NEEDED = 260
#     MIN_SPEECH_FRAMES     = 185
#     MAX_SPEECH_FRAMES     = (48000 * 15) // 128
#     MIN_SAMPLES_16K       = 16000

#     # Vocab: keep top N terms in the dynamic prompt
#     MAX_VOCAB_TERMS       = 30

#     HALLUCINATION_PATTERNS = {
#         "you", "thank you", "thank you.", "thank you for watching",
#         "thank you for watching.", "thanks for watching",
#         "please subscribe", ".", "...",
#     }

#     async def connect(self):
#         await self.accept()
#         print("✅ WebSocket connected")
#         self._reset_state()

#     def _reset_state(self):
#         self.speech_frames      = []
#         self.silence_count      = 0
#         self.is_speaking        = False
#         self.detected_lang      = None

#         # Rolling context: last 3 raw transcripts for Whisper continuity
#         self.transcript_history: list[str] = []

#         # Dynamic vocabulary: word → frequency count across all utterances
#         # High-frequency domain terms naturally float to the top
#         self.vocab: Counter = Counter()

#     async def disconnect(self, close_code):
#         print(f"❌ Disconnected ({close_code})")
#         self._reset_state()

#     # ────────────────────────────────────────────────────────────────────────
#     async def receive(self, text_data=None, bytes_data=None):
#         if not bytes_data or not HAS_MLX:
#             return

#         frame = np.frombuffer(bytes_data, dtype=np.int16)
#         rms   = int(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))

#         if rms >= self.SILENCE_THRESHOLD:
#             self.is_speaking   = True
#             self.silence_count = 0
#             self.speech_frames.append(frame)

#             if len(self.speech_frames) >= self.MAX_SPEECH_FRAMES:
#                 print("⚠️  Max length — force flushing")
#                 await self._flush()
#         else:
#             if self.is_speaking:
#                 self.silence_count += 1
#                 self.speech_frames.append(frame)

#                 if self.silence_count >= self.SILENCE_FRAMES_NEEDED:
#                     if len(self.speech_frames) >= self.MIN_SPEECH_FRAMES:
#                         await self._flush()
#                     else:
#                         print("⚡ Too short — discarding")
#                     self._reset_state()

#     # ────────────────────────────────────────────────────────────────────────
#     async def _flush(self):
#         wav_path = None
#         try:
#             pcm_int16 = np.concatenate(self.speech_frames)
#             pcm_float = pcm_int16.astype(np.float32) / 32768.0

#             # Normalise amplitude
#             peak = np.abs(pcm_float).max()
#             if peak > 0:
#                 pcm_float = pcm_float * (0.9 / peak)

#             resampled = self._resample(pcm_float)
#             resampled = self._pre_emphasis(resampled)

#             if len(resampled) < self.MIN_SAMPLES_16K:
#                 print(f"⚡ Too short ({len(resampled)} samples) — discarding")
#                 return

#             energy = float(np.abs(resampled).mean())
#             if energy < 0.004:
#                 print(f"⚡ Energy too low ({energy:.4f}) — discarding")
#                 return

#             wav_fd, wav_path = tempfile.mkstemp(suffix=".wav")
#             os.close(wav_fd)
#             with wave.open(wav_path, "wb") as wf:
#                 wf.setnchannels(1)
#                 wf.setsampwidth(2)
#                 wf.setframerate(self.TARGET_SAMPLE_RATE)
#                 wf.writeframes((resampled * 32768).astype(np.int16).tobytes())

#             duration_s = len(resampled) / self.TARGET_SAMPLE_RATE
#             print(f"🎙️  Transcribing {duration_s:.1f}s | vocab={len(self.vocab)} terms")

#             prompt = self._build_prompt()
#             print(f"📝 Prompt: {prompt}")

#             loop   = asyncio.get_event_loop()
#             result = await loop.run_in_executor(
#                 None,
#                 lambda: mlx_whisper.transcribe(
#                     wav_path,
#                     path_or_hf_repo="mlx-community/whisper-large-v3-mlx",
#                     temperature=0.0,
#                     # beam_size=5,
#                     condition_on_previous_text=True,
#                     initial_prompt=prompt,
#                     fp16=True,
#                     language=self.detected_lang or None,
#                     word_timestamps=True,
#                 )
#             )

#             text = result.get("text", "").strip()

#             if not text:
#                 print("⚠️  Empty transcript — skipping")
#                 return

#             if text.lower().rstrip(".…! ") in self.HALLUCINATION_PATTERNS:
#                 print(f"🚫 Hallucination: '{text}' — discarding")
#                 return

#             if len(text.split()) < 2 and duration_s < 1.5:
#                 print(f"⚡ Single word in short clip — discarding")
#                 return

#             segments = result.get("segments", [])
#             if segments:
#                 avg_no_speech = sum(
#                     s.get("no_speech_prob", 0) for s in segments
#                 ) / len(segments)
#                 if avg_no_speech > 0.6:
#                     print(f"🚫 no_speech_prob={avg_no_speech:.2f} — discarding")
#                     return

#             if not self.detected_lang:
#                 self.detected_lang = result.get("language", "en")
#                 print(f"🌐 Language locked: {self.detected_lang}")

#             # ── Update dynamic vocab and context from confirmed transcript ──
#             self._update_vocab(text)
#             self.transcript_history.append(text)
#             if len(self.transcript_history) > 3:
#                 self.transcript_history.pop(0)

#             print(f"✅ '{text}'")
#             await self.send(text_data=json.dumps({
#                 "text": text,
#                 "language": self.detected_lang,
#                 "final": True,
#             }))

#         except Exception as e:
#             print(f"❌ Transcription error: {e}")

#         finally:
#             if wav_path and os.path.exists(wav_path):
#                 os.remove(wav_path)

#     # ────────────────────────────────────────────────────────────────────────
#     def _update_vocab(self, text: str):
#         """
#         Extract meaningful tokens from a confirmed transcript and add them
#         to the dynamic vocabulary counter.

#         Rules:
#         - Strip punctuation, lowercase for stop-word check
#         - Skip stop words and single characters
#         - Preserve original casing for the prompt (NDA stays NDA)
#         - Boost weight of ALL-CAPS tokens (abbreviations like NDA, MOU)
#           since these are the hardest for Whisper and most valuable to reinforce
#         """
#         # Tokenise — keep original case
#         tokens = re.findall(r"[A-Za-z'-]+", text)

#         for token in tokens:
#             lower = token.lower()

#             if lower in STOP_WORDS:
#                 continue
#             if len(token) < 2:
#                 continue

#             # Abbreviations (ALL CAPS, 2-6 chars) get triple weight
#             # because they're the most likely to be misheard
#             if token.isupper() and 2 <= len(token) <= 6:
#                 self.vocab[token] += 3
#             else:
#                 self.vocab[token] += 1

#     def _build_prompt(self) -> str:
#         """
#         Build the Whisper initial_prompt dynamically from:

#         1. Top-N domain terms extracted from the user's own speech so far
#            (frequency-ranked, so terms the user repeats rise to the top)
#         2. Last 3 raw transcripts for sentence-level continuity

#         On the very first utterance the vocab is empty so we send a minimal
#         neutral prompt. By the second utterance Whisper already has context.
#         """
#         parts = []

#         # Part 1: dynamic vocabulary
#         if self.vocab:
#             top_terms = [
#                 term for term, _ in self.vocab.most_common(self.MAX_VOCAB_TERMS)
#             ]
#             parts.append("Terms: " + ", ".join(top_terms) + ".")

#         # Part 2: rolling transcript context
#         if self.transcript_history:
#             parts.append("Previous: " + " ".join(self.transcript_history))

#         # Fallback on very first utterance — neutral, no domain assumptions
#         if not parts:
#             return "Dictation."

#         return " ".join(parts)

#     # ────────────────────────────────────────────────────────────────────────
#     def _pre_emphasis(self, audio: np.ndarray, coeff: float = 0.97) -> np.ndarray:
#         return np.append(
#             audio[0], audio[1:] - coeff * audio[:-1]
#         ).astype(np.float32)

#     def _resample(self, audio: np.ndarray) -> np.ndarray:
#         orig_len   = len(audio)
#         target_len = int(orig_len * self.TARGET_SAMPLE_RATE / self.INPUT_SAMPLE_RATE)
#         if target_len <= 0:
#             return audio
#         return np.interp(
#             np.linspace(0, orig_len, target_len),
#             np.arange(orig_len),
#             audio,
#         ).astype(np.float32)

import json
import asyncio
import os
import re
import tempfile
import wave
import httpx
from collections import Counter
from channels.generic.websocket import AsyncWebsocketConsumer
import numpy as np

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
    # ── YOUR COLAB URL ──────────────────────────────────────────────────────
    COLAB_URL = "https://retool-puppy-jumble.ngrok-free.dev/transcribe"

    # ── VAD config ──────────────────────────────────────────────────────────
    INPUT_SAMPLE_RATE     = 48000
    TARGET_SAMPLE_RATE    = 16000
    SILENCE_THRESHOLD     = 1500
    SILENCE_FRAMES_NEEDED = 260
    MIN_SPEECH_FRAMES     = 185
    MAX_SPEECH_FRAMES     = (48000 * 15) // 128
    MIN_SAMPLES_16K       = 16000
    MAX_VOCAB_TERMS       = 30

    # ── Language normalisation map ────────────────────────────────────────────
    # No hard ALLOWED_LANGS in production — any language Whisper detects is valid.
    # We only normalise codes that map to the same script (ur → hi = Devanagari).
    NORMALISE_LANGS = {"ur": "hi"}

    # ── Rolling window — soft language memory, never a lock ──────────────────
    LANG_WINDOW_SIZE = 5

    # ── Devanagari Unicode block — U+0900..U+097F ────────────────────────────
    DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]+")

    # ── Hallucination patterns — both Latin and Devanagari scripts ───────────
    HALLUCINATION_PATTERNS = {
        # English
        "you", "thank you", "thank you.", "thank you for watching",
        "thank you for watching.", "thanks for watching",
        "please subscribe", ".", "...",
        # Hindi / Marathi common Whisper hallucinations
        "धन्यवाद", "धन्यवाद।", "सब्सक्राइब करें", "सब्सक्राइब करा",
        "धन्यवाद देखने के लिए", "धन्यवाद पाहण्यासाठी",
        "आभारी आहे", "कृपया सब्सक्राइब करा",
    }

    # ────────────────────────────────────────────────────────────────────────
    async def connect(self):
        await self.accept()
        print("✅ WebSocket connected")
        self._reset_state()

    def _reset_state(self):
        self.speech_frames = []
        self.silence_count = 0
        self.is_speaking   = False

        # Rolling window of the last N detected languages — never a hard lock.
        # Used ONLY as a fallback soft-hint when Whisper returns out-of-domain
        # language codes like "ja" or "zh".
        self.recent_langs: list[str] = []

        self.transcript_history: list[str] = []
        self.vocab: Counter = Counter()

    async def disconnect(self, close_code):
        print(f"❌ Disconnected ({close_code})")
        self._reset_state()

    # ────────────────────────────────────────────────────────────────────────
    async def receive(self, text_data=None, bytes_data=None):
        if not bytes_data:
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

            peak = np.abs(pcm_float).max()
            if peak > 0:
                pcm_float = pcm_float * (0.9 / peak)

            resampled = self._resample(pcm_float)
            resampled = self._pre_emphasis(resampled)

            if len(resampled) < self.MIN_SAMPLES_16K:
                return

            wav_fd, wav_path = tempfile.mkstemp(suffix=".wav")
            os.close(wav_fd)
            with wave.open(wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self.TARGET_SAMPLE_RATE)
                wf.writeframes((resampled * 32768).astype(np.int16).tobytes())

            # Snapshot the prompt BEFORE we send audio — used by Filter 1 below.
            # On first utterance _build_prompt() returns "" → no initial_prompt sent,
            # which eliminates the prompt-bleeding source entirely.
            sent_prompt = self._build_prompt()

            print("🎙️ Sending audio to Colab (auto-detect)…")
            result = await self._call_colab_whisper(wav_path, sent_prompt=sent_prompt)
            if not result:
                return

            # ── FILTER 1: Prompt-echo guard ──────────────────────────────────
            # ROOT FIX for "यह बातचीत मराठी और अंग्रेज़ी में है।" appearing.
            #
            # Whisper treats initial_prompt as "fake previous speech". With
            # temperature=0.0 and short/ending audio, Whisper continues generating
            # from the prompt context — transcribing the PROMPT itself as output.
            #
            # Two-layer defence:
            #   a) No seed prompt on first utterance (sent_prompt="") → no bleed source
            #   b) If transcript is a verbatim substring of the prompt we sent → discard
            text_raw = result.get("text", "").strip()
            if sent_prompt and text_raw:
                t_norm = text_raw.lower().rstrip("।. …!?")
                p_norm = sent_prompt.lower()
                if len(t_norm) > 5 and t_norm in p_norm:
                    print(f"🚫 Prompt echo: '{text_raw[:60]}'. Discarding.")
                    return

            # ── FILTER 2: Language normalisation & script-mismatch fix ───────
            # Any language Whisper returns is valid in production.
            # Only normalise codes that map to the same script (ur → hi).
            detected_this_turn = result.get("language", "en")
            detected_this_turn = self.NORMALISE_LANGS.get(
                detected_this_turn, detected_this_turn
            )

            dev_ratio = self._devanagari_ratio(text_raw)
            # If Whisper says "en" but text is mostly Devanagari, correct it
            if detected_this_turn == "en" and dev_ratio > 0.30:
                corrected = self._majority_lang_hint(fallback="hi")
                print(f"🔤 Script mismatch: 'en' but {dev_ratio:.0%} Devanagari → '{corrected}'.")
                detected_this_turn = corrected

            # ── FILTER 3: Foreign-script discard ─────────────────────────────
            # If detected lang is hi/mr but text has no Devanagari or Latin chars
            # (e.g. still Greek after all attempts), the result is garbage → discard.
            text = text_raw
            if detected_this_turn in {"hi", "mr"}:
                if text and dev_ratio < 0.10 and not re.search(r"[A-Za-z]", text):
                    print(
                        f"🚫 Foreign-script garbage "
                        f"(lang='{detected_this_turn}', text='{text[:40]}'). Discarding."
                    )
                    return

            # ── FILTER 4: Hallucination patterns ────────────────────────────
            norm_pats = {p.lower().rstrip("।. …! ") for p in self.HALLUCINATION_PATTERNS}
            if not text or text.lower().rstrip("।. …! ") in norm_pats:
                print(f"🚫 Hallucination: '{text}'")
                return

            # ── FILTER 5: no_speech_prob ─────────────────────────────────────
            segments = result.get("segments", [])
            if segments:
                avg_no_speech = (
                    sum(s.get("no_speech_prob", 0) for s in segments) / len(segments)
                )
                if avg_no_speech > 0.6:
                    print(f"🚫 no_speech_prob={avg_no_speech:.2f} — discarding")
                    return

            # ── Update rolling state ─────────────────────────────────────────
            self.recent_langs.append(detected_this_turn)
            if len(self.recent_langs) > self.LANG_WINDOW_SIZE:
                self.recent_langs.pop(0)

            self._update_vocab(text)
            self.transcript_history.append(text)
            if len(self.transcript_history) > 3:
                self.transcript_history.pop(0)

            print(f"✅ [{detected_this_turn}] '{text}'")

            await self.send(text_data=json.dumps({
                "text": text,
                "language": detected_this_turn,
                "final": True,
            }))

        except Exception as e:
            print(f"❌ Transcription error: {e}")
        finally:
            if wav_path and os.path.exists(wav_path):
                os.remove(wav_path)


    # ────────────────────────────────────────────────────────────────────────
    def _majority_lang_hint(self, fallback: str = "hi") -> str:
        """
        Returns the most frequent language from the rolling window.
        Used for script-mismatch correction. Falls back to 'hi' when empty.
        """
        if not self.recent_langs:
            return fallback
        counts = Counter(self.recent_langs)
        return counts.most_common(1)[0][0]

    def _devanagari_ratio(self, text: str) -> float:
        """Returns the fraction of non-whitespace characters that are Devanagari."""
        if not text:
            return 0.0
        non_ws = [c for c in text if not c.isspace()]
        if not non_ws:
            return 0.0
        dev_count = sum(1 for c in non_ws if "\u0900" <= c <= "\u097F")
        return dev_count / len(non_ws)

    # ────────────────────────────────────────────────────────────────────────
    async def _call_colab_whisper(
        self,
        wav_path: str,
        sent_prompt: str = "",
        force_language: str | None = None,
    ):
        """
        Sends the wav file and context prompt to Google Colab.

        Args:
          sent_prompt:    The prompt built by _build_prompt(). Pass "" on first
                          utterance — Colab API sanitises "" → None → no initial_prompt.
          force_language: None → Whisper auto-detects (production default).
                          'hi'/'mr'/... → force a specific language (script-fix only).
        """
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                with open(wav_path, "rb") as f:
                    files = {"file": ("audio.wav", f, "audio/wav")}

                    # Only include 'prompt' when there is real content.
                    # Empty string → Colab API sanitises to None → no initial_prompt.
                    data: dict = {}
                    if sent_prompt:
                        data["prompt"] = sent_prompt

                    params: dict = {}
                    if force_language:
                        params["language"] = force_language

                    response = await client.post(
                        self.COLAB_URL,
                        files=files,
                        data=data,
                        params=params,
                    )

            if response.status_code == 200:
                return response.json()
            else:
                print(f"❌ Colab returned error: {response.status_code}")
                return None

        except Exception as e:
            print(f"❌ Network error calling Colab: {e}")
            return None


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

    # ────────────────────────────────────────────────────────────────────────
    def _update_vocab(self, text: str):
        """
        Extract meaningful tokens from a confirmed transcript and add them
        to the dynamic vocabulary counter.

        Supports BOTH scripts:
          - Latin   → English words and romanised HinEnglish
          - Devanagari → Hindi and Marathi native-script words

        Rules:
          - Skip English stop words and single characters
          - Preserve original casing for Latin tokens (NDA stays NDA)
          - ALL-CAPS Latin abbreviations (NDA, MOU, PIL) get triple weight
          - Devanagari words each get +1 (all are domain-significant by default)
        """
        # ── Latin tokens ──────────────────────────────────────────────────
        for token in re.findall(r"[A-Za-z'-]+", text):
            lower = token.lower()
            if lower in STOP_WORDS or len(token) < 2:
                continue
            if token.isupper() and 2 <= len(token) <= 6:
                self.vocab[token] += 3   # NDA, MOU, PIL, etc.
            else:
                self.vocab[token] += 1

        # ── Devanagari tokens ─────────────────────────────────────────────
        for token in self.DEVANAGARI_RE.findall(text):
            if len(token) >= 2:          # skip single matras / punctuation
                self.vocab[token] += 1

    def _build_prompt(self) -> str:
        """
        Build the Whisper initial_prompt from REAL transcript history only.

        Returns "" on the very first utterance (no vocab, no history yet).
        Empty string → Colab API treats as None → NO initial_prompt to Whisper.

        Why NO seed prompt on first utterance?
        ════════════════════════════════════════
        Whisper treats initial_prompt as "fake previous speech". With
        temperature=0.0, if audio ends ambiguously or is short, Whisper
        continues generating from the prompt — transcribing the PROMPT itself.

        This was the cause of the bug where Whisper returned:
          "यह बातचीत मराठी और अंग्रेज़ी में है।"
        ...which is verbatim text from the old trilingual seed prompt.

        Fix: No seed on first utterance. After that, real speech acts as
        context. Whisper-large-v3 auto-detects accurately from audio alone.
        """
        parts = []

        # Part 1: domain vocab from actual speech (Latin + Devanagari)
        if self.vocab:
            top_terms = [term for term, _ in self.vocab.most_common(self.MAX_VOCAB_TERMS)]
            parts.append(", ".join(top_terms))

        # Part 2: last 3 real transcripts (genuine speech as context)
        if self.transcript_history:
            parts.append(" | ".join(self.transcript_history))

        # "" on first utterance → no initial_prompt → no bleeding source
        return " ".join(parts)
