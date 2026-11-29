import { AutoTokenizer, AutoModelForCausalLM, Tensor } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3";

const START_TOKEN_ID = 50256; // GPT-2 <|endoftext|>
const cache = new Map(); // modelId -> { tokenizer, model }

async function getModel(modelId) {
  if (cache.has(modelId)) return cache.get(modelId);
  self.postMessage({ type: "status", message: `Downloading ${modelId}… (first time only)`, progress: 5 });

  const tokenizer = await AutoTokenizer.from_pretrained(modelId);
  const model = await AutoModelForCausalLM.from_pretrained(modelId, {
    dtype: "q8",
    progress_callback: (e) => {
      if (e.status === "progress" && e.file && e.file.endsWith(".onnx")) {
        self.postMessage({
          type: "status",
          message: `Downloading ${modelId}… ${Math.round(e.progress || 0)}%`,
          progress: Math.round(e.progress || 0),
        });
      }
    },
  });

  const entry = { tokenizer, model };
  cache.set(modelId, entry);
  return entry;
}

function logSoftmaxRow(data, offset, V) {
  let max = -Infinity;
  for (let j = 0; j < V; j++) {
    if (data[offset + j] > max) max = data[offset + j];
  }
  let sum = 0;
  for (let j = 0; j < V; j++) {
    sum += Math.exp(data[offset + j] - max);
  }
  const logZ = max + Math.log(sum);
  return (id) => data[offset + id] - logZ;
}

async function analyzeSentence(modelId, text) {
  const { tokenizer, model } = await getModel(modelId);
  const encoded = tokenizer.encode(text);
  const ids = [START_TOKEN_ID, ...encoded];
  const n = ids.length;

  const input_ids = new Tensor("int64", BigInt64Array.from(ids.map(BigInt)), [1, n]);
  const attention_mask = new Tensor("int64", new BigInt64Array(n).fill(1n), [1, n]);
  const { logits } = await model({ input_ids, attention_mask });

  const V = logits.dims[2];
  const data = logits.data;

  const rows = [];
  let sumLog = 0;
  for (let i = 1; i < n; i++) {
    const logP = logSoftmaxRow(data, (i - 1) * V, V);
    const p = Math.exp(logP(ids[i]));
    sumLog += -Math.log(Math.max(p, 1e-12));
    rows.push({ token: tokenizer.decode([ids[i]]), p });
  }
  const perplexity = Math.exp(sumLog / Math.max(rows.length, 1));

  // Top 8 next tokens after the whole sentence
  const lastLogP = logSoftmaxRow(data, (n - 1) * V, V);
  const probs = [];
  for (let j = 0; j < V; j++) {
    probs.push([j, Math.exp(lastLogP(j))]);
  }
  probs.sort((a, b) => b[1] - a[1]);
  const topNext = probs.slice(0, 8).map(([id, p]) => ({
    token: tokenizer.decode([id]),
    p,
  }));

  return { rows, perplexity, topNext };
}

self.onmessage = async (event) => {
  const { id, type, modelId, text, sentences } = event.data;
  try {
    if (type === "single") {
      self.postMessage({ type: "status", message: "Calculating token probabilities…", progress: null });
      const result = await analyzeSentence(modelId, text);
      self.postMessage({ id, type: "single_result", result });
    } else if (type === "batch") {
      const results = [];
      for (let idx = 0; idx < sentences.length; idx++) {
        const s = sentences[idx];
        self.postMessage({
          type: "status",
          message: `Batch: analyzing ${idx + 1} of ${sentences.length}…`,
          progress: Math.round(((idx + 1) / sentences.length) * 100),
        });
        const res = await analyzeSentence(modelId, s);
        results.push({ sentence: s, tokens: res.rows.length, perplexity: res.perplexity });
      }
      self.postMessage({ id, type: "batch_result", results });
    }
  } catch (err) {
    self.postMessage({ id, type: "error", error: err?.message || String(err) });
  }
};
