import fs from "node:fs";
import path from "node:path";

const REFUSAL_STRING =
  "I cannot answer this based on the provided NASA ARSET course materials.";

const STOPWORDS = new Set([
  "the", "a", "an", "is", "are", "was", "were", "in", "on", "of", "to", "for",
  "and", "or", "with", "by", "from", "at", "as", "be", "that", "this", "it",
  "what", "how", "why", "when", "where", "which", "who", "do", "does", "can",
]);

let cachedIndex = null;
let cachedBm25 = null;

function tokenize(text) {
  const matches = (text || "").toLowerCase().match(/[a-z0-9]+(?:-[a-z0-9]+)*/g) || [];
  return matches.filter((t) => t.length > 1 && !STOPWORDS.has(t));
}

function loadIndex() {
  if (cachedIndex) return cachedIndex;
  const indexPath = path.join(process.cwd(), "public", "data", "index.json");
  cachedIndex = JSON.parse(fs.readFileSync(indexPath, "utf8"));

  const chunks = cachedIndex.chunks || [];
  const docLens = [];
  const tfList = [];
  const df = new Map();
  let totalLen = 0;

  for (const c of chunks) {
    const toks = tokenize(c.text);
    docLens.push(toks.length);
    totalLen += toks.length;
    const tf = new Map();
    for (const t of toks) tf.set(t, (tf.get(t) || 0) + 1);
    tfList.push(tf);
    for (const term of tf.keys()) df.set(term, (df.get(term) || 0) + 1);
  }

  cachedBm25 = {
    N: chunks.length,
    avgdl: totalLen / Math.max(chunks.length, 1),
    docLens,
    tfList,
    df,
  };
  return cachedIndex;
}

function bm25Rank(query, topK = 24) {
  const index = loadIndex();
  const { N, avgdl, docLens, tfList, df } = cachedBm25;
  const qTerms = tokenize(query);
  if (!qTerms.length || N === 0) return [];

  const k1 = 1.5;
  const b = 0.75;
  const scored = [];

  for (let i = 0; i < N; i++) {
    let score = 0;
    const dl = docLens[i];
    const tf = tfList[i];
    for (const term of qTerms) {
      const freq = tf.get(term) || 0;
      if (!freq) continue;
      const nq = df.get(term) || 0;
      const idf = Math.log(1 + (N - nq + 0.5) / (nq + 0.5));
      score +=
        idf * ((freq * (k1 + 1)) / (freq + k1 * (1 - b + b * (dl / Math.max(avgdl, 1e-6)))));
    }
    if (score > 0) scored.push({ idx: i, score });
  }

  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, topK).map((s) => ({
    chunk: index.chunks[s.idx],
    score: s.score,
  }));
}

async function embedQuery(query, apiKey, model, dim) {
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:embedContent?key=${apiKey}`;
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: `models/${model}`,
      content: { parts: [{ text: query }] },
      taskType: "RETRIEVAL_QUERY",
      outputDimensionality: dim || 256,
    }),
  });
  if (!res.ok) throw new Error(`Embedding error (${res.status})`);
  const data = await res.json();
  const vals = data.embedding?.values || [];
  let norm = 0;
  for (const v of vals) norm += v * v;
  norm = Math.sqrt(norm) || 1;
  return vals.map((v) => v / norm);
}

function denseRank(queryVec, topK = 24) {
  const index = loadIndex();
  const scored = [];
  for (let i = 0; i < index.chunks.length; i++) {
    const emb = index.chunks[i].embedding;
    if (!emb || emb.length !== queryVec.length) continue;
    let dot = 0;
    for (let j = 0; j < emb.length; j++) dot += emb[j] * queryVec[j];
    scored.push({ idx: i, score: dot });
  }
  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, topK).map((s) => ({
    chunk: index.chunks[s.idx],
    score: s.score,
  }));
}

function rrfFuse(denseItems, bm25Items, topN = 8, k = 60) {
  const map = new Map();
  denseItems.forEach((item, i) => {
    const id = item.chunk.id;
    const entry = map.get(id) || { chunk: item.chunk, rrf: 0, denseRank: null, bm25Rank: null };
    entry.rrf += 1 / (k + i + 1);
    entry.denseRank = i + 1;
    map.set(id, entry);
  });
  bm25Items.forEach((item, i) => {
    const id = item.chunk.id;
    const entry = map.get(id) || { chunk: item.chunk, rrf: 0, denseRank: null, bm25Rank: null };
    entry.rrf += 1 / (k + i + 1);
    entry.bm25Rank = i + 1;
    map.set(id, entry);
  });
  return Array.from(map.values())
    .sort((a, b) => b.rrf - a.rrf)
    .slice(0, topN);
}

async function generateGroundedAnswer(query, contextText, apiKey) {
  const preferredModel = process.env.VERA_MODEL || "gemini-3.5-flash-lite";
  const models = Array.from(new Set([preferredModel, "gemini-2.5-flash-lite", "gemini-2.5-flash"]));

  const systemInstruction =
    "You are an expert NASA Remote Sensing and Earth Observation Operations Assistant. " +
    "Answer technical questions accurately and concisely using ONLY the provided excerpts.\n\n" +
    "STRICT GROUNDING PROTOCOL:\n" +
    "1. Base your answer EXCLUSIVELY on the provided context excerpts. Do not use external knowledge.\n" +
    `2. If the excerpts do not contain sufficient evidence to answer the question, reply with ONLY:\n   ${REFUSAL_STRING}\n` +
    "3. Every factual claim MUST include an inline citation matching the exact bracketed tag from the excerpts (e.g., [NASA_ARSET_Course_Notes2.pdf p.13]).\n";

  const prompt = `CONTEXT EXCERPTS:\n${contextText}\n\nUSER QUESTION:\n${query}`;
  let lastErr = "Generation failed";

  for (const model of models) {
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${apiKey}`;
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        system_instruction: { parts: [{ text: systemInstruction }] },
        contents: [{ role: "user", parts: [{ text: prompt }] }],
        generationConfig: { temperature: 0.0 },
      }),
    });
    if (res.ok) {
      const data = await res.json();
      const text =
        data.candidates?.[0]?.content?.parts?.map((p) => p.text || "").join("").trim() ||
        REFUSAL_STRING;
      return { text, model };
    }
    const errBody = await res.json().catch(() => ({}));
    const errMsg = errBody?.error?.message || "";
    lastErr = `Model ${model} HTTP ${res.status}${errMsg ? ": " + errMsg : ""}`;
  }
  throw new Error(lastErr);
}

export default async function handler(req, res) {
  if (req.method !== "POST") {
    res.status(405).json({ error: "Method not allowed" });
    return;
  }

  const apiKey = (process.env.GEMINI_API_KEY || "").trim().replace(/^["']|["']$/g, "");
  if (!apiKey) {
    res.status(500).json({ error: "Missing GEMINI_API_KEY environment variable on server." });
    return;
  }

  try {
    const body = typeof req.body === "string" ? JSON.parse(req.body) : req.body || {};
    const query = String(body.query || "").trim();
    const mode = ["hybrid", "dense", "bm25"].includes(body.mode) ? body.mode : "hybrid";
    const topK = Math.max(2, Math.min(12, Number(body.topK) || 8));

    if (!query) {
      res.status(400).json({ error: "Query is required." });
      return;
    }

    const index = loadIndex();
    const t0 = performance.now();
    const fetchK = mode === "dense" ? topK : Math.max(topK * 3, 20);
    let selected = [];
    let effectiveMode = mode;

    if (mode === "bm25" || !index.embedding_model) {
      effectiveMode = "bm25";
      selected = bm25Rank(query, topK).map((x) => ({
        chunk: x.chunk,
        score: x.score,
        metricLabel: "BM25",
      }));
    } else if (mode === "dense") {
      const qVec = await embedQuery(query, apiKey, index.embedding_model, index.embedding_dim);
      selected = denseRank(qVec, topK).map((x) => ({
        chunk: x.chunk,
        score: x.score,
        metricLabel: "COSINE",
      }));
    } else {
      const [qVec, bm25Items] = await Promise.all([
        embedQuery(query, apiKey, index.embedding_model, index.embedding_dim),
        Promise.resolve(bm25Rank(query, fetchK)),
      ]);
      const denseItems = denseRank(qVec, fetchK);
      selected = rrfFuse(denseItems, bm25Items, topK, 60).map((x) => ({
        chunk: x.chunk,
        score: x.rrf,
        metricLabel: "RRF",
        denseRank: x.denseRank,
        bm25Rank: x.bm25Rank,
      }));
    }

    const retrievalMs = Math.round((performance.now() - t0) * 10) / 10;

    const contextText = selected
      .map((s) => `[${s.chunk.source} p.${s.chunk.page}]: ${s.chunk.text.trim()}`)
      .join("\n\n---\n\n");

    const tGen = performance.now();
    const { text: answer, model: modelUsed } = await generateGroundedAnswer(
      query,
      contextText,
      apiKey
    );
    const generationMs = Math.round(performance.now() - tGen);
    const abstained = answer.toLowerCase().includes(REFUSAL_STRING.toLowerCase());

    res.status(200).json({
      query,
      mode: effectiveMode,
      topK,
      model: modelUsed,
      retrievalMs,
      generationMs,
      abstained,
      answer,
      sources: selected.map((s, idx) => ({
        rank: idx + 1,
        id: s.chunk.id,
        source: s.chunk.source,
        page: s.chunk.page,
        text: s.chunk.text,
        score: Number(s.score.toFixed(4)),
        metricLabel: s.metricLabel,
        denseRank: s.denseRank || null,
        bm25Rank: s.bm25Rank || null,
      })),
    });
  } catch (err) {
    res.status(500).json({ error: err.message || "Unexpected server error" });
  }
}
