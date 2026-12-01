# Ethics

- **Asset and voice licensing.** All sets, characters, materials, overlays, sound effects and the fallback music
  score are generated procedurally by code in this repository. The default background track is supplied by the
  user in `assets/music/`; it is git-ignored so the repository never redistributes it, and the user is responsible
  for having the rights to use it, especially before publishing a video. No proprietary Minecraft or Roblox textures, maps, sounds, logos or
  characters are used. Narration uses stock voices from the configured TTS provider (ElevenLabs, an
  OpenAI-compatible endpoint, the local Kokoro model, or macOS `say`). StoryForge never clones voices and does
  not support voice-cloning models (such as XTTS or F5-TTS); the childlike narrator is an adult or young-adult stock
  voice raised a few semitones with FFmpeg, not an imitation of any real person. The default Kokoro narrator is the
  stock `af_sarah` voice (`af_heart` before REVISE2); emotional deliveries (yell, whisper, sad and so on) are plain
  FFmpeg speed, pitch, volume and filter changes applied to that same stock voice. Kokoro (model weights and the
  `kokoro-onnx` runtime) is licensed under Apache-2.0, so it is free to use, including commercially; its model files
  are downloaded at setup time and are not redistributed in this repository.
- **Content spam risks.** Because one command can produce a complete video, the tool could be used to flood
  platforms with low-effort content. StoryForge has no upload or auto-posting feature, and it renders one job at a
  time.
- **Human approval before external publication.** A person should watch every video and review its script before
  publishing it anywhere. Nothing is published automatically.
- **Publication disclosure.** Rendered media contains no watermark or AI disclosure. You are responsible for adding
  any disclosure your platform or audience requires when you publish.
