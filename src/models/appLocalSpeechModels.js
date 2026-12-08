// App-managed MLX engines are distinct from the signed catalog's ONNX models.
// Apply this local extension after catalog verification and on every replacement.
export const COHERE_MLX_MODEL_IDS = new Set([
  "cohere-transcribe-2.0-nano",
  "cohere-transcribe-2.0",
]);

export function withAppLocalSpeechModels(catalog) {
  const models = {};
  for (const id of COHERE_MLX_MODEL_IDS) {
    const nano = id.endsWith("-nano");
    models[id] = {
      name: nano ? "Cohere Transcribe 2 Nano" : "Cohere Transcribe 2",
      description: nano
        ? "Fast local transcription with verbatim fillers and word timestamps. Apple silicon only."
        : "Larger local model for difficult audio, with verbatim fillers and word timestamps. Uses more memory. Apple silicon only.",
      size: nano ? "0.9 GB" : "4.3 GB",
      sizeMb: nano ? 900 : 4320,
      language: "multilingual",
      supportedLanguages: ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"],
      runtime: "offline",
      modelType: "cohere-mlx",
      organization: { id: "cohere", name: "Cohere" },
      license: "Apache-2.0",
      modelCardUrl: `https://huggingface.co/CohereLabs/${id}`,
      // Download and cache validation are owned by the MLX manager, never the ONNX downloader.
      downloadUrl: `https://huggingface.co/CohereLabs/${id}`,
      extractDir: id,
    };
  }
  return { ...catalog, parakeetModels: { ...catalog.parakeetModels, ...models } };
}
