const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

test("both MLX models survive catalog replacement without changing the verified input", () => {
  const source = fs.readFileSync(path.join(__dirname, "../../src/models/appLocalSpeechModels.js"), "utf8")
    .replaceAll("export ", "");
  const extend = vm.runInNewContext(`${source}\nwithAppLocalSpeechModels`, { Set });
  const input = { parakeetModels: { old: { name: "An existing ONNX model" } } };
  const original = JSON.stringify(input);
  const output = extend(input);
  for (const model of ["cohere-transcribe-2.0-nano", "cohere-transcribe-2.0"]) {
    assert.equal(output.parakeetModels[model].modelType, "cohere-mlx");
    assert.equal(output.parakeetModels[model].organization.id, "cohere");
    assert.equal(output.parakeetModels[model].runtime, "offline");
    assert.equal(extend(output).parakeetModels[model].modelType, "cohere-mlx");
  }
  assert.equal(output.parakeetModels.old, input.parakeetModels.old);
  assert.equal(JSON.stringify(input), original);
});
