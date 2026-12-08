const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const test = require("node:test");
const {
  CohereMlx,
  FILES,
  MODELS,
  installedSnapshot,
  getMlxCapability,
} = require("../../src/helpers/cohereMlx");

test("only macOS 14+ arm64 machines can select MLX", () => {
  for (const [platform, arch, systemVersion, expected] of [
    ["darwin", "arm64", "14.0", true],
    ["darwin", "arm64", "13.9", false],
    ["darwin", "x64", "27.0", false],
    ["linux", "arm64", "6.8", false],
  ])
    assert.equal(getMlxCapability({ platform, arch, systemVersion }).supported, expected);
});

test("each Cohere model reuses its own complete pinned snapshot and prefers app-owned files", (t) => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "cohere-cache-"));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const previousHub = process.env.HF_HUB_CACHE;
  process.env.HF_HUB_CACHE = root;
  t.after(() => {
    if (previousHub === undefined) delete process.env.HF_HUB_CACHE;
    else process.env.HF_HUB_CACHE = previousHub;
  });
  for (const [model, { revision, weightsBytes }] of Object.entries(MODELS)) {
    const shared = path.join(root, "models--CohereLabs--" + model, "snapshots", revision);
    const owned = path.join(root, "owned", model);
    assert.equal(installedSnapshot(model, owned), null);
    for (const directory of [shared, owned]) {
      for (const file of FILES) {
        const filename = path.join(directory, file);
        fs.mkdirSync(path.dirname(filename), { recursive: true });
        fs.writeFileSync(filename, "x");
        // Sparse fixture: validate the real file length without allocating model weights.
        if (file === "model.safetensors") fs.truncateSync(filename, weightsBytes);
      }
      assert.deepEqual(installedSnapshot(model, owned), {
        directory,
        bytes: weightsBytes + FILES.length - 1,
      });
    }
    fs.truncateSync(path.join(owned, "model.safetensors"), weightsBytes - 1);
    assert.equal(installedSnapshot(model, owned).directory, shared);
    fs.unlinkSync(path.join(shared, "tokenizer.json"));
    assert.equal(installedSnapshot(model, owned), null);
  }
});

test("cancelling a queued or active recording propagates across policy and decoder work", async () => {
  const mlx = new CohereMlx();
  let started;
  const active = new Promise((resolve) => {
    started = resolve;
  });
  const running = mlx.schedule(
    { requestId: "first" },
    (signal) =>
      new Promise((resolve, reject) => {
        started();
        signal.addEventListener("abort", () => reject(signal.reason), { once: true });
      })
  );
  await active;
  const queued = mlx.schedule({ requestId: "second" }, () => assert.fail("queued decoder started"));
  mlx.cancel("second");
  const stopped = mlx.stop();
  await Promise.all([running, queued].map((job) => assert.rejects(job, { name: "AbortError" })));
  await stopped;
  assert.equal(mlx.requests.size, 0);
  assert.equal(await mlx.schedule({}, () => "ready"), "ready");
});
