import asyncio
import json
import os
import shutil
import threading
import wave
import queue
from datetime import datetime

import numpy as np
import sounddevice as sd
import webview

# Використовуємо правильний імпорт для нової SDK зі строгими типами
from google import genai
from google.genai import types

# Configuration
CONFIG_FILE = "settings.json"
HISTORY_DIR = "history"
PROMPTS_DIR = "prompts"
SAMPLE_RATE = 24000  # частота дискретизації для аудіо
CHANNELS = 1
# Точне ім'я моделі для Live API в AI Studio
MODEL_ID = "gemini-3.1-flash-live-preview"


class Backend:
    def __init__(self):
        self._window = None
        self.settings = self._load_settings()
        self.is_live = False
        self.is_recording = False
        self.recorded_chunks = []
        self.client = None
        self.session = None
        self.audio_out_stream = None
        self.audio_queue = queue.Queue()
        self.loop = None
        self.thread = None
        self.current_session_id = None

        if not os.path.exists(HISTORY_DIR):
            os.makedirs(HISTORY_DIR)
        if not os.path.exists(PROMPTS_DIR):
            os.makedirs(PROMPTS_DIR)
            # Створюємо дефолтний промт, якщо папка порожня
            with open(os.path.join(PROMPTS_DIR, "default.txt"), "w", encoding="utf-8") as f:
                f.write("You are a native English teacher. You must ONLY speak English. Focus on clear pronunciation.")

    def _load_settings(self):
        # Міграція з config.txt, якщо він існує
        if os.path.exists("config.txt") and not os.path.exists(CONFIG_FILE):
            with open("config.txt", "r") as f:
                key = f.read().strip()
                settings = {"api_key": key, "active_prompt": "default.txt", "active_voice": "Puck"}
                with open(CONFIG_FILE, "w") as f_out:
                    json.dump(settings, f_out)
            os.remove("config.txt")
            return settings

        if os.path.exists(CONFIG_FILE):
            with open(CONFIG_FILE, "r") as f:
                return json.load(f)
        return {"api_key": None, "active_prompt": "default.txt", "active_voice": "Puck"}

    def _save_settings(self):
        with open(CONFIG_FILE, "w") as f:
            json.dump(self.settings, f)

    def _get_system_instruction(self):
        # 1. Базовий промт
        prompt_name = self.settings.get("active_prompt", "default.txt")
        path = os.path.join(PROMPTS_DIR, prompt_name)
        system_instruction = ""
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                system_instruction = f.read()
        
        # 2. Додаємо контекст сесії, якщо він є
        if self.current_session_id:
            ctx_path = os.path.join(HISTORY_DIR, self.current_session_id, "context.txt")
            if os.path.exists(ctx_path):
                with open(ctx_path, "r", encoding="utf-8") as f:
                    system_instruction += "\n\n[Attached Context]:\n" + f.read()
                    
        return system_instruction if system_instruction else "You are a helpful English teacher."

    def start_background_tasks(self):
        """Запускається строго після завантаження вікна, щоб уникнути блокування WebView2."""
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()
        
        # Запускаємо споживач аудіо
        threading.Thread(target=self._audio_consumer, daemon=True).start()

        if self.settings.get("api_key"):
            try:
                self.client = genai.Client(api_key=self.settings["api_key"])
            except Exception as e:
                print(f"Error initializing Gemini client: {e}")

        try:
            self.audio_out_stream = sd.OutputStream(
                samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="int16"
            )
            self.audio_out_stream.start()
        except Exception as e:
            print(f"Audio output error: {e}")
            self.audio_out_stream = None

        self.init_app()

    def _audio_consumer(self):
        while True:
            chunk = self.audio_queue.get()
            if self.audio_out_stream:
                self.audio_out_stream.write(np.frombuffer(chunk, dtype="int16"))
            self.audio_queue.task_done()

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()  # type: ignore

    def _log_to_ui(self, message):
        if self._window:
            safe_msg = message.replace("'", "\\'").replace("\n", " ")
            self._window.evaluate_js(f"window.api.showSystemMessage('{safe_msg}')")

    # Session Management
    def get_sessions(self):
        folders = [f for f in os.listdir(HISTORY_DIR) if os.path.isdir(os.path.join(HISTORY_DIR, f))]
        folders.sort(reverse=True)
        return json.dumps(folders)

    def create_new_session(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_name = f"session_{timestamp}"
        self.current_session_id = session_name
        
        session_path = os.path.join(HISTORY_DIR, session_name)
        os.makedirs(session_path, exist_ok=True)
        
        filepath = os.path.join(session_path, "history.json")
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump([], f)
        return session_name

    def load_session(self, session_id):
        self.current_session_id = session_id
        filepath = os.path.join(HISTORY_DIR, session_id, "history.json")
        if os.path.exists(filepath):
            with open(filepath, "r", encoding="utf-8") as f:
                return f.read()
        return "[]"

    def delete_session(self, session_id):
        folder_path = os.path.join(HISTORY_DIR, session_id)
        if os.path.exists(folder_path):
            shutil.rmtree(folder_path)
        if self.current_session_id == session_id:
            self.current_session_id = None
        return True

    def rename_session(self, session_id, new_name):
        clean_name = "".join([c for c in new_name if c.isalnum() or c in (' ', '_', '-')]).strip()
        if not clean_name: clean_name = "session"
        new_folder_name = f"session_{clean_name}"
        
        old_path = os.path.join(HISTORY_DIR, session_id)
        new_path = os.path.join(HISTORY_DIR, new_folder_name)
        
        if os.path.exists(old_path):
            os.rename(old_path, new_path)
            if self.current_session_id == session_id:
                self.current_session_id = new_folder_name
            return new_folder_name
        return session_id

    def set_session_context(self, text):
        if not self.current_session_id:
            self.create_new_session()
        
        path = os.path.join(HISTORY_DIR, self.current_session_id, "context.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"Context saved to {path}")
        return True

    def has_session_context(self):
        if self.current_session_id:
            path = os.path.join(HISTORY_DIR, self.current_session_id, "context.txt")
            exists = os.path.exists(path)
            print(f"Checking context for {self.current_session_id}: {exists}")
            return exists
        return False

    def delete_session_context(self):
        if self.current_session_id:
            path = os.path.join(HISTORY_DIR, self.current_session_id, "context.txt")
            if os.path.exists(path):
                os.remove(path)
        return True

    # Prompt Management
    def get_prompts(self):
        files = [f for f in os.listdir(PROMPTS_DIR) if f.endswith(".txt")]
        return json.dumps(files)

    def get_prompt_content(self, name):
        path = os.path.join(PROMPTS_DIR, name)
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return f.read()
        return ""

    def save_prompt(self, old_name, new_name, content):
        if old_name and old_name != new_name:
            old_path = os.path.join(PROMPTS_DIR, old_name)
            if os.path.exists(old_path):
                os.remove(old_path)
        
        safe_name = os.path.basename(new_name)
        if not safe_name.endswith(".txt"):
            safe_name += ".txt"
        path = os.path.join(PROMPTS_DIR, safe_name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return safe_name

    def delete_prompt(self, name):
        path = os.path.join(PROMPTS_DIR, name)
        if os.path.exists(path):
            os.remove(path)
        if self.settings.get("active_prompt") == name:
            self.settings["active_prompt"] = "default.txt"
            self._save_settings()
        return True

    def set_active_prompt(self, name):
        self.settings["active_prompt"] = name
        self._save_settings()
        return True

    def get_active_prompt(self):
        return self.settings.get("active_prompt", "default.txt")

    # Voice Management
    def get_active_voice(self):
        return self.settings.get("active_voice", "Puck")

    def set_active_voice(self, voice_name):
        self.settings["active_voice"] = voice_name
        self._save_settings()
        return True

    def _get_history_context(self):
        if not self.current_session_id:
            return ""
        
        filepath = os.path.join(HISTORY_DIR, self.current_session_id, "history.json")
        if not os.path.exists(filepath):
            return ""
            
        with open(filepath, "r", encoding="utf-8") as f:
            try:
                history = json.load(f)
            except:
                return ""
            
        context_str = "Previous conversation history:\n"
        for msg in history[-30:]: 
            context_str += f"{msg['role'].upper()}: {msg['text']}\n"
        return context_str

    def _update_session_timestamp(self):
        new_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        new_name = f"session_{new_timestamp}"
        
        old_path = os.path.join(HISTORY_DIR, self.current_session_id)
        new_path = os.path.join(HISTORY_DIR, new_name)
        
        if os.path.exists(old_path) and old_path != new_path:
            os.rename(old_path, new_path)
            self.current_session_id = new_name
            if self._window:
                self._window.evaluate_js("refreshSessionList()")

    def _save_history(self, role, text, audio_data=None):
        if not self.current_session_id:
            self.create_new_session()
        
        self._update_session_timestamp()

        session_path = os.path.join(HISTORY_DIR, self.current_session_id)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        audio_filename = None

        if audio_data is not None:
            audio_filename = f"{timestamp}_{role}.wav"
            audio_path = os.path.join(session_path, audio_filename)
            try:
                with wave.open(audio_path, "wb") as wf:
                    wf.setnchannels(CHANNELS)
                    wf.setsampwidth(2)  # 16-bit
                    wf.setframerate(SAMPLE_RATE)
                    wf.writeframes(audio_data)
            except Exception as e:
                print(f"Error saving audio: {e}")

        entry = {
            "timestamp": timestamp,
            "role": role,
            "text": text,
            "audio": audio_filename,
        }

        history_file = os.path.join(session_path, "history.json")
        history = []
        if os.path.exists(history_file):
            try:
                with open(history_file, "r", encoding="utf-8") as f:
                    history = json.load(f)
            except:
                pass
        history.append(entry)
        try:
            with open(history_file, "w", encoding="utf-8") as f:
                json.dump(history, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"Error saving history JSON: {e}")

        return entry

    # JS API methods
    def init_app(self):
        if not self.settings.get("api_key"):
            self._log_to_ui(
                "⚠️ API Key not found! Please put your Gemini API key in settings.json and restart the app."
            )
        else:
            self._log_to_ui("Welcome! I am ready to help you with your English.")

    def get_history(self):
        if self.current_session_id:
            return self.load_session(self.current_session_id)
        return "[]"

    def play_audio_file(self, filename):
        if not self.audio_out_stream or not self.current_session_id:
            return
        filepath = os.path.join(HISTORY_DIR, self.current_session_id, filename)
        if os.path.exists(filepath):
            threading.Thread(
                target=self._play_wav, args=(filepath,), daemon=True
            ).start()

    def _play_wav(self, filepath):
        try:
            with wave.open(filepath, "rb") as wf:
                data = wf.readframes(wf.getnframes())
                if self.audio_out_stream:
                    self.audio_out_stream.write(np.frombuffer(data, dtype="int16"))
        except Exception as e:
            print(f"Playback error: {e}")

    def start_recording(self):
        if not self.settings.get("api_key"):
            self._log_to_ui("Please provide API Key in settings.json")
            return
        self.is_recording = True
        self.recorded_chunks = []
        threading.Thread(target=self._record_audio_thread, daemon=True).start()

    def stop_recording(self):
        self.is_recording = False

    def start_live(self):
        if not self.settings.get("api_key") or not self.loop:
            self._log_to_ui("Please provide API Key in settings.json")
            return
        if self.is_live:
            return
        self.is_live = True
        asyncio.run_coroutine_threadsafe(self._live_session_task(), self.loop)

    def stop_live(self):
        self.is_live = False

    def send_text(self, text):
        if not self.settings.get("api_key") or not self.loop:
            self._log_to_ui("Please provide API Key in settings.json")
            return

        self._save_history("user", text)

        if self.is_live and self.session:
            asyncio.run_coroutine_threadsafe(
                self.session.send(input=text, end_of_turn=True), self.loop
            )
        else:
            asyncio.run_coroutine_threadsafe(self._single_turn_task(text), self.loop)

    def _record_audio_thread(self):
        try:

            def callback(indata, frames, time, status):
                if self.is_recording:
                    self.recorded_chunks.append(indata.copy())

            with sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="int16",
                callback=callback,
            ):
                while self.is_recording:
                    sd.sleep(100)

            if self.recorded_chunks and self.loop:
                audio_data = np.concatenate(self.recorded_chunks)
                self._save_history("user", "[Audio Message]", audio_data.tobytes())
                asyncio.run_coroutine_threadsafe(
                    self._single_turn_task(audio_data.tobytes(), is_audio=True),
                    self.loop,
                )
        except Exception as e:
            self._log_to_ui(f"Microphone Error: {str(e)}")

    async def _process_responses(self, session, is_live=False):
        full_text = ""
        full_audio = []
        started_message = False

        try:
            async for response in session.receive():
                server_content = response.server_content
                if not server_content:
                    continue

                text_chunk = None
                if server_content.output_transcription:
                    text_chunk = server_content.output_transcription.text
                elif server_content.model_turn:
                    for part in server_content.model_turn.parts:
                        if part.text:
                            text_chunk = part.text
                            break

                if text_chunk and self._window:
                    if not started_message:
                        self._window.evaluate_js("window.api.onModelResponseStarted()")
                        started_message = True
                    full_text += text_chunk
                    safe_text = text_chunk.replace("'", "\\'").replace("\n", "\\n")
                    self._window.evaluate_js(
                        f"window.api.onModelTextChunk('{safe_text}')"
                    )

                if server_content.model_turn:
                    for part in server_content.model_turn.parts:
                        if part.inline_data and part.inline_data.data:
                            audio_chunk = part.inline_data.data
                            self.audio_queue.put(audio_chunk)
                            full_audio.append(audio_chunk)

                if server_content.turn_complete or server_content.generation_complete:
                    if full_text or full_audio:
                        audio_bytes = b"".join(full_audio) if full_audio else None
                        entry = self._save_history("model", full_text, audio_bytes)
                        if entry.get("audio") and self._window:
                            self._window.evaluate_js(
                                f"window.api.setLastMessageAudio('{entry['audio']}')"
                            )

                    if is_live:
                        full_text = ""
                        full_audio = []
                        started_message = False
                    else:
                        return
        except Exception as e:
            print(f"Error inside response processing: {e}")

    async def _single_turn_task(self, data, is_audio=False):
        if not self.client:
            return
        
        history_context = self._get_history_context()
        system_instruction = self._get_system_instruction()
        voice_name = self.settings.get("active_voice", "Puck")
        
        config = types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=voice_name
                    )
                )
            ),
            system_instruction=types.Content(
                parts=[types.Part(text=system_instruction)]
            ),
        )

        for attempt in range(3):
            try:
                async with self.client.aio.live.connect(
                    model=MODEL_ID, config=config
                ) as session:
                    if history_context:
                        await session.send(input=f"Context: {history_context}", end_of_turn=False)

                    if is_audio:
                        await session.send(
                            input=types.LiveClientContentRealtimeInput(
                                media_chunks=[types.Blob(data=data, mime_type="audio/pcm")]
                            ),
                            end_of_turn=True,
                        )
                    else:
                        await session.send(input=data, end_of_turn=True)

                    await self._process_responses(session, is_live=False)
                    return
            except Exception as e:
                print(f"Attempt {attempt+1} failed: {e}")
                if attempt < 2:
                    await asyncio.sleep(2)
                    continue
                self._log_to_ui(f"Error: {str(e)}")

    async def _live_session_task(self):
        if not self.client:
            return
        
        history_context = self._get_history_context()
        system_instruction = self._get_system_instruction()
        voice_name = self.settings.get("active_voice", "Puck")
        
        config = types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=voice_name
                    )
                )
            ),
            system_instruction=types.Content(
                parts=[types.Part(text=system_instruction)]
            ),
        )

        for attempt in range(3):
            try:
                async with self.client.aio.live.connect(
                    model=MODEL_ID, config=config
                ) as session:
                    if history_context:
                        await session.send(input=f"Context: {history_context}", end_of_turn=False)
                    
                    self.session = session
                    self._log_to_ui("Live session connected.")

                    receive_task = asyncio.create_task(
                        self._process_responses(session, is_live=True)
                    )

                    async def send_loop():
                        def callback(indata, frames, time, status):
                            if self.is_live and self.session and self.loop:
                                audio_bytes = indata.tobytes()
                                self.loop.call_soon_threadsafe(
                                    lambda: asyncio.create_task(
                                        session.send(
                                            input=types.LiveClientContentRealtimeInput(
                                                media_chunks=[
                                                    types.Blob(
                                                        data=audio_bytes,
                                                        mime_type="audio/pcm",
                                                    )
                                                ]
                                            )
                                        )
                                    )
                                )

                        try:
                            with sd.InputStream(
                                samplerate=SAMPLE_RATE,
                                channels=CHANNELS,
                                dtype="int16",
                                callback=callback,
                            ):
                                while self.is_live:
                                    await asyncio.sleep(0.1)
                        except Exception as e:
                            if self.loop:
                                self.loop.call_soon_threadsafe(
                                    lambda e=e: self._log_to_ui(f"Mic Error: {e}")
                                )

                    await asyncio.wait(
                        [receive_task, send_loop()], return_when=asyncio.FIRST_COMPLETED
                    )
                    return
            except Exception as e:
                print(f"Live Attempt {attempt+1} failed: {e}")
                if attempt < 2:
                    await asyncio.sleep(2)
                    continue
                self._log_to_ui(f"Live Error: {str(e)}")
        
        self.is_live = False
        self.session = None
        self._log_to_ui("Live session disconnected.")


def main():
    backend = Backend()
    window = webview.create_window(
        "English Immersion Teacher",
        "index.html",
        js_api=backend,
        width=1000,
        height=800,
    )
    if window:
        backend._window = window
        window.events.loaded += backend.start_background_tasks
        webview.start(debug=True)


if __name__ == "__main__":
    main()
