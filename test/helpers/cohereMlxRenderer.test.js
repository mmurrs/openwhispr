const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");
const { randomUUID } = require("node:crypto");

// Exercise the actual renderer method without starting devices or a browser.
function loadMethod(transcribe) {
  const source = fs.readFileSync(path.join(__dirname, "../../src/helpers/audioManager.js"), "utf8");
  const start = source.indexOf("  async processWithLocalParakeet(");
  const end = source.indexOf("  async getAPIKey()", start);
  assert.ok(start >= 0 && end > start);
  const context = {
    neverCancelled: () => false,
    isCohereMlxModel: (id) => ["cohere-transcribe-2.0-nano", "cohere-transcribe-2.0"].includes(id),
    getSettings: () => ({ allowOpenAIFallback: true, useLocalWhisper: true }),
    getBaseLanguageCode: (language) => language,
    performance,
    crypto: { randomUUID },
    DOMException,
    logger: { debug() {} },
    isTranscriptionPolicyRefusal: () => false,
    window: { electronAPI: { transcribeLocalParakeet: transcribe } },
  };
  return vm.runInNewContext(`(class Subject { ${source.slice(start, end)} })`, context);
}

for (const model of ["cohere-transcribe-2.0-nano", "cohere-transcribe-2.0"]) {
  test(`${model} keeps verbatim text and word times without invoking cleanup`, async () => {
    const words = [{ word: "um", start: 0, end: 0.3 }];
    let request;
    const Subject = loadMethod(async (_audio, options) => {
      request = options;
      return { success: true, text: "Um, keep this.", words, segments: [] };
    });
    const subject = Object.assign(new Subject(), {
      getEffectiveSttLanguage: () => "en",
      processTranscription: () => assert.fail("Verbatim transcript was sent to cleanup"),
      processWithOpenAIAPI: () => assert.fail("Local audio was sent to cloud fallback"),
    });
    const result = await subject.processWithLocalParakeet(new Blob(["audio"]), model);
    assert.equal(result.text, "Um, keep this.");
    assert.equal(result.words, words);
    assert.equal(result.source, "local-cohere-mlx");
    assert.equal(request.model, model);
    assert.equal(typeof request.requestId, "string");
    assert.equal(subject._cohereMlxRequestId, null);
  });

  test(`${model} never falls back to a cloud provider on failure`, async () => {
    const Subject = loadMethod(async () => { throw new Error("Local runtime unavailable"); });
    const subject = Object.assign(new Subject(), {
      getEffectiveSttLanguage: () => "en",
      processWithOpenAIAPI: () => assert.fail("Local audio was sent to cloud fallback"),
    });
    await assert.rejects(subject.processWithLocalParakeet(new Blob(["audio"]), model), /Local runtime unavailable/);
    assert.equal(subject._cohereMlxRequestId, null);
  });
}
