const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { execFile } = require("node:child_process");

const MODELS = Object.freeze({
  "cohere-transcribe-2.0-nano": {
    revision: "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8",
    weightsBytes: 912147414,
    weightsSha256: "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14",
  },
  "cohere-transcribe-2.0": {
    revision: "48365bd792a8542f8a833ee468c261106a9dc80d",
    weightsBytes: 4294823566,
    weightsSha256: "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30",
  },
});

function isCohereMlx(model) {
  return Object.hasOwn(MODELS, model);
}
const FILES = [
  "config.json",
  "model.safetensors",
  "fp8_scales.safetensors",
  "generation_config.json",
  "processor_config.json",
  "tokenizer.json",
  "tokenizer_config.json",
  "special_tokens_map.json",
  "chat_template.jinja",
  "alignment_tokenizer/tokenizer.json",
  "alignment_tokenizer/tokenizer_config.json",
];

function weightsSize(model, directory) {
  try {
    let total = 0;
    for (const file of FILES) {
      const stat = fs.statSync(path.join(directory, file));
      if (!stat.isFile() || !stat.size) return 0;
      if (file === "model.safetensors" && stat.size !== MODELS[model].weightsBytes) return 0;
      total += stat.size;
    }
    return total;
  } catch {
    return 0;
  }
}

function installedSnapshot(model, ownedDirectory) {
  if (!isCohereMlx(model)) throw new Error("Unknown Cohere MLX model.");
  const hfHome =
    process.env.HF_HOME ||
    path.join(process.env.XDG_CACHE_HOME || path.join(os.homedir(), ".cache"), "huggingface");
  const hub =
    process.env.HF_HUB_CACHE || process.env.HUGGINGFACE_HUB_CACHE || path.join(hfHome, "hub");
  const shared = path.join(
    hub,
    "models--CohereLabs--" + model,
    "snapshots",
    MODELS[model].revision
  );
  for (const directory of [ownedDirectory, shared]) {
    const bytes = weightsSize(model, directory);
    if (bytes) return { directory, bytes };
  }
  return null;
}

function getMlxCapability({
  platform = process.platform,
  arch = process.arch,
  systemVersion = process.getSystemVersion?.(),
} = {}) {
  if (
    platform !== "darwin" ||
    arch !== "arm64" ||
    (systemVersion && parseInt(systemVersion, 10) < 14)
  )
    return {
      supported: false,
      code: "COHERE_MLX_UNSUPPORTED_OS",
      message: "Cohere Transcribe 2 requires Apple silicon and macOS 14 or later.",
    };
  return { supported: true };
}

function pythonRuntime() {
  const capability = getMlxCapability();
  if (!capability.supported)
    throw Object.assign(new Error(capability.message), { code: capability.code });
  const app = process.versions.electron && require("electron").app;
  const candidates = [
    process.env.OPENWHISPR_MLX_PYTHON,
    process.resourcesPath && path.join(process.resourcesPath, "mlx-runtime/bin/python3"),
    app && path.join(app.getPath("userData"), "runtimes/mlx/bin/python3"),
  ].filter(Boolean);
  for (const candidate of candidates) {
    try {
      fs.accessSync(candidate, fs.constants.X_OK);
      return candidate;
    } catch {}
  }
  throw new Error(
    "Cohere MLX requires a Python runtime with mlx-audio 0.6.10. Set OPENWHISPR_MLX_PYTHON to that environment’s Python executable."
  );
}

function runWorker(directory, language, input, signal) {
  signal.throwIfAborted();
  const python = pythonRuntime();
  // Electron can read this file inside app.asar. Python cannot open an ASAR path.
  const source = fs.readFileSync(path.join(__dirname, "../workers/cohere_mlx.py"), "utf8");
  const env = {
    ...process.env,
    HF_HUB_OFFLINE: "1",
    TRANSFORMERS_OFFLINE: "1",
    HF_HUB_DISABLE_TELEMETRY: "1",
  };
  return new Promise((resolve, reject) => {
    const child = execFile(
      python,
      ["-I", "-c", source, directory, language],
      {
        env,
        maxBuffer: 32 * 1024 * 1024,
        killSignal: "SIGKILL",
      },
      (error, stdout, stderr) => {
        signal.removeEventListener("abort", abort);
        if (signal.aborted) return reject(signal.reason);
        if (error)
          return reject(
            new Error(stderr.trim().split("\n").pop() || "Cohere MLX worker exited unexpectedly.")
          );
        try {
          resolve(JSON.parse(stdout));
        } catch {
          reject(new Error("Invalid response from the Cohere MLX worker."));
        }
      }
    );
    const abort = () => child.kill("SIGKILL");
    signal.addEventListener("abort", abort, { once: true });
    // The child can exit with a runtime error before consuming a large recording.
    child.stdin.on("error", () => {});
    child.stdin.end(input);
  });
}

class CohereMlx {
  constructor() {
    this.requests = new Map();
    this.tail = Promise.resolve();
  }

  cancel(requestId) {
    this.requests.get(requestId)?.abort();
  }

  stop() {
    for (const controller of this.requests.values()) controller.abort();
    return this.tail;
  }

  async schedule(options, operation) {
    const requestId = options.requestId || Symbol();
    if (this.requests.has(requestId))
      throw new Error("Duplicate Cohere MLX transcription request.");
    const controller = new AbortController();
    const signal = options.signal
      ? AbortSignal.any([controller.signal, options.signal])
      : controller.signal;
    this.requests.set(requestId, controller);
    // Register synchronously, before policy resolution, and serialize GPU access across both models.
    const task = this.tail.then(() => {
      signal.throwIfAborted();
      return operation(signal);
    });
    this.tail = task.catch(() => {});
    try {
      return await task;
    } finally {
      this.requests.delete(requestId);
    }
  }

  async transcribe(model, directory, audio, options) {
    options.signal.throwIfAborted();
    const installed = installedSnapshot(model, directory);
    if (!installed) throw new Error("Cohere model not downloaded. Download it in Settings.");
    const { isPcm16Mono16kWav, convertBufferToWav } = require("./ffmpegUtils");
    const wav = isPcm16Mono16kWav(audio)
      ? audio
      : await convertBufferToWav(audio, { signal: options.signal, localFilesOnly: true });
    const language = options.language?.trim().toLowerCase().split(/[-_]/)[0] || "auto";
    return runWorker(installed.directory, language, wav, options.signal);
  }

  async download(model, directory, signal, onProgress) {
    pythonRuntime();
    if (installedSnapshot(model, directory)) return;
    const { downloadFile, checkDiskSpace } = require("./downloadUtils");
    const parent = path.dirname(directory);
    await fs.promises.mkdir(parent, { recursive: true });
    const { revision, weightsBytes, weightsSha256 } = MODELS[model];
    const estimatedBytes = weightsBytes + 5_000_000;
    if (!(await checkDiskSpace(parent, estimatedBytes)).ok)
      throw new Error("Insufficient disk space to download " + model);
    const staging = await fs.promises.mkdtemp(path.join(parent, "temp-extract-cohere-"));
    const replacement = path.join(staging, "model");
    try {
      let completed = 0;
      for (const file of FILES) {
        const target = path.join(replacement, file);
        await fs.promises.mkdir(path.dirname(target), { recursive: true });
        await downloadFile(
          `https://huggingface.co/CohereLabs/${model}/resolve/${revision}/${file}`,
          target,
          {
            signal,
            expectedSha256: file === "model.safetensors" ? weightsSha256 : undefined,
            onProgress: (received) => onProgress(completed + received, estimatedBytes),
          }
        );
        completed += (await fs.promises.stat(target)).size;
      }
      if (signal.aborted) throw Object.assign(new Error("Download cancelled"), { isAbort: true });
      if (!weightsSize(model, replacement)) throw new Error("Cohere model download is incomplete.");
      // Only replace a damaged app-owned directory after the new snapshot has fully downloaded.
      const backup = path.join(staging, "incomplete");
      if (fs.existsSync(directory)) await fs.promises.rename(directory, backup);
      try {
        await fs.promises.rename(replacement, directory);
      } catch (error) {
        if (fs.existsSync(backup)) await fs.promises.rename(backup, directory);
        throw error;
      }
    } finally {
      await fs.promises.rm(staging, { recursive: true, force: true });
    }
  }
}

module.exports = {
  CohereMlx,
  isCohereMlx,
  FILES,
  MODELS,
  installedSnapshot,
  pythonRuntime,
  getMlxCapability,
  weightsSize,
};
