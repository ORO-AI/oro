import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const shared = new Map();
globalThis.ngx = {
  shared: { oro_models: {
    get: (key) => shared.get(key),
    set: (key, value) => shared.set(key, value),
  } },
};
const script = readFileSync(new URL("../docker/proxy/validate_model.js", import.meta.url), "utf8");
const proxy = (await import(`data:text/javascript,${encodeURIComponent(script)}`)).default;

const chutesId = "Qwen/Qwen3.8-27B-TEE";
const openrouterId = "qwen/qwen3.8-27b";

// The validator's usage endpoint: reports land here, answered with `usage.status`.
const usage = { reports: [], status: 204, upstream: null };

function request(model, provider, catalogs, modelHeaders = {}, uri = "/inference/chat/completions", caller = undefined, fields = {}) {
  const calls = [];
  usage.reports = [];
  const r = {
    method: "POST",
    uri,
    requestText: JSON.stringify({ model, ...fields }),
    headersIn: { Authorization: provider === "openrouter" ? "Bearer sk-or-test" : "Bearer cak_test" },
    headersOut: {},
    variables: { args: "" },
    error: () => {},
    return(status, body) { this.status = status; this.body = body; },
    subrequest(uri, options, callback) {
      if (uri === "/_inference_usage") {
        if (usage.throws) throw new Error("subrequest failed");
        usage.reports.push({ report: JSON.parse(options.body), returned: this.status !== undefined });
        callback({ status: usage.status });
        return;
      }
      calls.push({ uri, options });
      if (uri === "/_inference_grant") callback({ status: 204, headersOut: { "X-ORO-Run-ID": "test", ...(caller ? { "X-ORO-Caller": caller } : {}) } });
      else if (uri === "/_backend_models") callback({ status: 200, responseText: JSON.stringify(catalogs[options.args.split("=")[1]]), headersOut: modelHeaders });
      else {
        // Upstream answers as if the first proxy-authored fallback took over.
        const sent = JSON.parse(options.body || "{}");
        callback(usage.upstream || { status: 200, responseText: JSON.stringify({ model: sent.models ? sent.models[1] : sent.model }), headersOut: {} });
      }
    },
  };
  proxy.validate(r);
  return { r, calls };
}

test("OpenRouter translates a cached Chutes alias and preserves native IDs", () => {
  shared.clear();
  const catalogs = {
    openrouter: { models: [openrouterId], aliases: { [chutesId]: openrouterId } },
  };
  const first = request(openrouterId, "openrouter", catalogs);
  const second = request(chutesId, "openrouter", catalogs);
  assert.equal(first.r.status, 200);
  assert.equal(second.r.status, 200);
  assert.equal(JSON.parse(shared.get("state:openrouter")).aliases[chutesId], openrouterId);
  assert.equal(second.calls.filter((call) => call.uri === "/_backend_models").length, 0);
  assert.equal(JSON.parse(second.calls.at(-1).options.body).model, openrouterId);
});

test("Mistral substitution comes from Backend aliases", () => {
  shared.clear();
  const nemo = "unsloth/Mistral-Nemo-Instruct-2407-TEE";
  const small = "mistralai/mistral-small-2603";
  const catalogs = { openrouter: { models: [small], aliases: { [nemo]: small } } };
  const { r, calls } = request(nemo, "openrouter", catalogs);
  assert.equal(r.status, 200);
  assert.equal(JSON.parse(calls.at(-1).options.body).model, small);
});

test("OpenRouter rejects missing or unallowlisted aliases", () => {
  shared.clear();
  const catalogs = { openrouter: { models: [openrouterId], aliases: { [chutesId]: "other/model" } } };
  assert.equal(request(chutesId, "openrouter", catalogs).r.status, 403);
  assert.equal(request("unknown/model", "openrouter", catalogs).r.status, 403);
});

test("a no-store fallback serves native IDs without replacing cached aliases", () => {
  shared.clear();
  const stale = { allowlist: [openrouterId], aliases: { [chutesId]: openrouterId }, expiresAt: Date.now() - 1 };
  shared.set("state:openrouter", JSON.stringify(stale));
  const catalogs = { openrouter: { models: [openrouterId], aliases: {} } };
  const headers = { "Cache-Control": "No-Store" };

  assert.equal(request(chutesId, "openrouter", catalogs, headers).r.status, 200);
  assert.deepEqual(JSON.parse(shared.get("state:openrouter")), stale);

  shared.clear();
  headers["Cache-Control"] = "no-store";
  assert.equal(request(openrouterId, "openrouter", catalogs, headers).r.status, 200);
  assert.equal(shared.size, 0);
});

test("Chutes retains the shopper simulator's Mistral mapping", () => {
  shared.clear();
  const nemo = "unsloth/Mistral-Nemo-Instruct-2407-TEE";
  const catalogs = { chutes: { models: [chutesId, nemo] } };
  assert.equal(request(openrouterId, "chutes", catalogs).r.status, 403);
  assert.equal(request(chutesId, "chutes", catalogs).r.status, 200);
  const { r, calls } = request("mistralai/mistral-small-2603", "chutes", catalogs);
  assert.equal(r.status, 200);
  assert.equal(JSON.parse(calls.at(-1).options.body).model, nemo);
});

test("decisions serve only the pinned disclosure reader, never on agent routes", () => {
  shared.clear();
  const jev = "typesafe/jev-1.13";
  const catalogs = { openrouter: { models: [openrouterId], aliases: {} } };
  const decisions = "/inference/alpha/decisions";
  const { r, calls } = request(jev, "openrouter", catalogs, {}, decisions, "validator");
  assert.equal(r.status, 200);
  assert.equal(calls.at(-1).uri, "/_openrouter_decisions");
  assert.equal(request(openrouterId, "openrouter", catalogs, {}, decisions, "validator").r.status, 403);
  assert.equal(request(jev, "openrouter", catalogs, {}, decisions).r.status, 403);
  assert.equal(request(jev, "openrouter", catalogs).r.status, 403);
});

test("strict schema routing is authored only for validator OpenRouter requests", () => {
  const schema = { type: "json_schema", json_schema: { name: "answer", strict: true, schema: { type: "object" } } };
  for (const [provider, caller, format, expected] of [
    ["openrouter", "validator", schema, { require_parameters: true }],
    ["openrouter", undefined, schema, undefined],
    ["openrouter", "validator", { type: "json_object" }, undefined],
    ["chutes", "validator", schema, undefined],
  ]) {
    shared.clear();
    const model = provider === "openrouter" ? openrouterId : chutesId;
    const catalogs = { [provider]: { models: [model], aliases: {} } };
    const { r, calls } = request(model, provider, catalogs, {}, undefined, caller, {
      response_format: format, provider: { only: ["attacker"] }, reasoning: { effort: "medium" },
    });
    assert.equal(r.status, 200);
    const forwarded = JSON.parse(calls.at(-1).options.body);
    assert.deepEqual(forwarded.provider, expected);
    assert.deepEqual(forwarded.response_format, format);
    assert.deepEqual(forwarded.reasoning, { effort: "medium" });
  }
});

test("the validator's Reader fallback fails over across models; agents' Gemini calls do not", () => {
  const gemini = "google/gemini-3.8-flash";
  const small = "mistralai/mistral-small-2603";
  const catalogs = { openrouter: { models: [gemini, small], aliases: {} } };
  for (const [model, caller, expected] of [
    [gemini, "validator", [gemini, "google/gemini-3.7-flash", "openai/gpt-6-sol"]],
    [gemini, undefined, undefined],
    [small, undefined, [small, "qwen/qwen3-30b-a3b-instruct-2507"]],
  ]) {
    shared.clear();
    const { r, calls } = request(model, "openrouter", catalogs, {}, undefined, caller, { models: ["attacker/model"] });
    assert.equal(r.status, 200);
    const forwarded = JSON.parse(calls.at(-1).options.body);
    assert.equal(forwarded.model, model);
    assert.deepEqual(forwarded.models, expected);
    assert.equal(proxy.details(r).includes(`served=${expected?.[1]}`), expected !== undefined);
  }
});

test("the validator's reader models skip the agent allowlist, pinned to their providers", () => {
  const readers = {
    "google/gemma-4-31b-it": ["deepinfra/fp8", "crusoe/bf16"],
    "openai/gpt-oss-120b": ["groq", "together"],
    "meta-llama/llama-4-maverick": ["parasail/fp8", "digitalocean"],
  };
  const schema = { type: "json_schema", json_schema: { name: "answer", schema: { type: "object" } } };
  const catalogs = { openrouter: { models: [openrouterId], aliases: { "google/gemma-4-31b-it": openrouterId } } };
  for (const [model, order] of Object.entries(readers)) {
    shared.clear();
    const { r, calls } = request(model, "openrouter", catalogs, {}, undefined, "validator", {
      provider: { order: ["attacker"], allow_fallbacks: true }, response_format: schema,
    });
    assert.equal(r.status, 200);
    assert.equal(calls.at(-1).uri, "/_openrouter_proxy/chat/completions");
    const forwarded = JSON.parse(calls.at(-1).options.body);
    assert.equal(forwarded.model, model);
    assert.deepEqual(forwarded.provider, { require_parameters: true, order, allow_fallbacks: false });
  }
});

test("agents cannot use the reader models, and readers never reach decisions or Chutes", () => {
  const catalogs = {
    openrouter: { models: [openrouterId], aliases: {} },
    chutes: { models: [chutesId] },
  };
  for (const model of ["google/gemma-4-31b-it", "openai/gpt-oss-120b", "meta-llama/llama-4-maverick"]) {
    shared.clear();
    for (const caller of [undefined, "agent", "Validator"]) {
      const { r, calls } = request(model, "openrouter", catalogs, {}, undefined, caller);
      assert.equal(r.status, 403);
      assert.equal(calls.filter((call) => call.uri.startsWith("/_openrouter")).length, 0);
    }
    assert.equal(request(model, "chutes", catalogs, {}, undefined, "validator").r.status, 403);
    assert.equal(request(model, "openrouter", catalogs, {}, "/inference/alpha/decisions", "validator").r.status, 403);
  }
  // A reader model an agent's allowlist does carry runs unpinned, like any agent model.
  shared.clear();
  const gemma = "google/gemma-4-31b-it";
  const { r, calls } = request(gemma, "openrouter", { openrouter: { models: [gemma], aliases: {} } });
  assert.equal(r.status, 200);
  assert.equal(JSON.parse(calls.at(-1).options.body).provider, undefined);
});

test("agent requests lose OpenRouter server-side tools; validator requests keep them", () => {
  const fn = { type: "function", function: { name: "lookup", parameters: { type: "object" } } };
  const search = { type: "openrouter:web_search" };
  const fields = {
    plugins: [{ id: "web" }], web_search_options: { search_context_size: "high" }, tools: [fn, search],
  };
  for (const provider of ["openrouter", "chutes"]) {
    const model = provider === "openrouter" ? openrouterId : chutesId;
    const catalogs = { [provider]: { models: [model], aliases: {} } };
    for (const [caller, tools] of [[undefined, [fn]], ["agent", [fn]], ["validator", [fn, search]]]) {
      shared.clear();
      const { r, calls } = request(model, provider, catalogs, {}, undefined, caller, fields);
      assert.equal(r.status, 200);
      const forwarded = JSON.parse(calls.at(-1).options.body);
      const kept = caller === "validator";
      assert.equal("plugins" in forwarded, kept);
      assert.equal("web_search_options" in forwarded, kept);
      assert.deepEqual(forwarded.tools, tools);
    }
    shared.clear();
    const { calls } = request(model, provider, catalogs, {}, undefined, undefined, { tools: [search] });
    assert.equal("tools" in JSON.parse(calls.at(-1).options.body), false);
  }
});

test("each model call's cost or refusal reaches the validator before the caller sees the reply", () => {
  const catalogs = { openrouter: { models: [openrouterId], aliases: {} } };
  const cost = { cost: 0.0123, prompt_tokens: 10 };
  const refusal = JSON.stringify({ error: { code: 403, message: "Key limit exceeded" } });
  for (const [upstream, report] of [
    [{ status: 200, responseText: JSON.stringify({ usage: cost }) }, { status: 200, usage: cost }],
    [{ status: 200, responseText: "not json" }, { status: 200 }],
    [{ status: 403, responseText: refusal }, { status: 403, error: refusal }],
    [{ status: 402, responseText: "x".repeat(5000) }, { status: 402, error: "x".repeat(800) }],
  ]) {
    for (const caller of [undefined, "validator"]) {
      shared.clear();
      usage.upstream = { headersOut: {}, ...upstream };
      const { r } = request(openrouterId, "openrouter", catalogs, {}, undefined, caller);
      assert.deepEqual(usage.reports, [{ report, returned: false }]);
      assert.equal(r.status, upstream.status);
      assert.equal(r.body, upstream.responseText);
    }
  }
  usage.upstream = null;
});

test("a failed usage report still returns the reply; refused requests and listings send none", () => {
  const catalogs = { openrouter: { models: [openrouterId], aliases: {} } };
  shared.clear();
  const upstream = JSON.stringify({ model: openrouterId, usage: { cost: 0.01 } });
  usage.upstream = { status: 200, responseText: upstream, headersOut: {} };
  // The validator answers 500, the 200 ms cap expires (504), or nothing listens (502).
  for (const status of [500, 504, 502]) {
    usage.status = status;
    const { r } = request(openrouterId, "openrouter", catalogs);
    assert.deepEqual([r.status, r.body, usage.reports.length], [200, upstream, 1]);
  }
  usage.status = 204;
  usage.throws = true;  // the report cannot even be sent
  const { r: unsent } = request(openrouterId, "openrouter", catalogs);
  assert.deepEqual([unsent.status, unsent.body], [200, upstream]);
  usage.throws = false;
  usage.upstream = null;
  assert.equal(request("unknown/model", "openrouter", catalogs).r.status, 403);
  assert.equal(usage.reports.length, 0);
  const { r } = request(openrouterId, "openrouter", catalogs);
  r.method = "GET";
  r.uri = "/inference/models";
  usage.reports = [];
  proxy.validate(r);
  assert.equal(usage.reports.length, 0);
});
