import assert from "node:assert/strict";
import test from "node:test";
import { buildTestRequest, convertRoute, hasOutput, parseModels, rankRoutes, routeFor, sameEndpoint } from "../routing.ts";

const chat = "openai-completions";
const responses = "openai-responses";
const messages = "anthropic-messages";
const google = "google-generative-ai";
const base = "https://gw.test/team";
const current = routeFor(`${base}/v1/chat/completions`, chat);

test("normalization keeps gateway prefixes and distinguishes typed versions from converted ones", () => {
	assert.equal(current.baseUrl, `${base}/v1`);
	assert.equal(routeFor(`${base}/v1/responses/`, chat).baseUrl, current.baseUrl);
	assert.equal(routeFor(`${base}/v1/chat/completions`, responses).baseUrl, current.baseUrl);
	assert.equal(routeFor(`${base}/v1/messages`, messages).baseUrl, base);
	assert.equal(routeFor(`${base}/v1/models`, messages).baseUrl, base);
	assert.equal(convertRoute(current, messages).baseUrl, base);
	assert.equal(routeFor(`${base}/v1`, google).baseUrl, current.baseUrl);
	const gemini = routeFor(`${base}/v1beta/models/gemini-x:generateContent`, google);
	assert.equal(gemini.baseUrl, `${base}/v1beta`);
	assert.deepEqual(convertRoute(current, google), gemini);
	assert.deepEqual(convertRoute(gemini, chat), current);
	assert.equal(convertRoute(gemini, messages).baseUrl, base);
	assert.equal(routeFor("localhost:11434/v1/models", chat).baseUrl, "http://localhost:11434/v1");
	assert.equal(routeFor("gw.test", responses).baseUrl, "https://gw.test");
	assert.equal(convertRoute(routeFor("gw.test", messages), chat).baseUrl, "https://gw.test/v1");
});

test("Gemini resource URLs keep the tenant and exactly one API version", () => {
	for (const version of ["", "/v1", "/v1beta", "/v1alpha"]) {
		for (const suffix of ["", "/", ":generateContent", ":streamGenerateContent"]) {
			const route = routeFor(`${base}${version}/models/gemini-2.5-flash${suffix}`, google);
			const expected = base + (version || "/v1beta");
			assert.equal(route.baseUrl, expected);
			assert.equal(buildTestRequest(route, "gemini-x").url, `${expected}/models/gemini-x:streamGenerateContent?alt=sse`);
		}
	}
});

test("an inherited endpoint ignores trailing slashes but not version or tenant", () => {
	assert.equal(sameEndpoint(`${base}/v1/`, current.baseUrl), true);
	assert.equal(sameEndpoint(`${base}/v1beta`, current.baseUrl), false);
	assert.equal(sameEndpoint("https://gw.test/v1", current.baseUrl), false);
});

test("rejects unsafe endpoints and Gemini paths", () => {
	for (const input of ["", "ftp://gw.test", "https://me:pw@gw.test", "gw.test?a", "gw.test#", "gw.test?", "a b"]) {
		assert.throws(() => routeFor(input, chat), /without credentials/);
	}
	for (const id of ["../m", ".", "..", "a/b", "a?b", "m:method", "m%2F"]) {
		assert.throws(() => buildTestRequest(convertRoute(current, google), id));
		assert.ok(!rankRoutes(id, current).some((route) => route.api === google));
	}
});

test("lists use the first valid case-sensitive ID and only explicit metadata", () => {
	assert.deepEqual(parseModels(["org/m", "m", "m", "", 1]), [{ id: "m" }, { id: "org/m" }]);
	assert.deepEqual(parseModels({ data: [{ id: " x " }, { id: "x", reasoning: true }, { id: "bad\nname" }, null] }), [{ id: "x" }]);
	assert.deepEqual(parseModels({ models: [{ name: "models/gemini-x", displayName: "Gemini" }] }), [{ id: "gemini-x", name: "Gemini" }]);
	assert.deepEqual(parseModels({ models: ["models/models/abc"] }), [{ id: "models/abc" }]);
	assert.deepEqual(parseModels([{ id: "models/m", reasoning: "true", input: ["image"] }]), [{ id: "models/m" }]);
	assert.deepEqual(parseModels([{ id: "Q", display_name: "Qwen", owned_by: "team", reasoning: true, input: ["text", "image"] }]),
		[{ id: "Q", name: "Qwen", owner: "team", reasoning: true, input: ["text", "image"] }]);
	assert.deepEqual(new Set(parseModels(["a", "A"]).map(({ id }) => id)), new Set(["a", "A"]));
	assert.deepEqual(parseModels({ data: 1 }), []);
});

test("override, ID, URL and provider hints produce distinct routes", () => {
	for (const [id, api] of [["gpt-5", responses], ["claude-sonnet", messages], ["gemini-x", google], ["qwen", chat],
		["DeepSeek", chat], ["Kimi", chat], ["o3-mini", responses], ["unknown", chat]] as const) {
		const routes = rankRoutes(id, current);
		assert.equal(routes[0].api, api);
		assert.equal(new Set(routes.map((r) => r.api)).size, 4);
		assert.equal(routes.length, 4);
	}
	const override = routeFor(`${base}/saved`, chat);
	assert.deepEqual(rankRoutes("gpt-5", current, undefined, override)[0], override);
	assert.equal(rankRoutes("unknown", routeFor("anthropic.test", chat))[0].api, messages);
	assert.equal(rankRoutes("qwen", routeFor("anthropic.test", messages))[0].api, chat);
	assert.equal(rankRoutes("gpt-5", routeFor(base, chat), `${base}/v1`)[0].baseUrl, `${base}/v1`);
	assert.equal(rankRoutes("gpt-5", routeFor(base, chat), "https://else.test/v1")[0].baseUrl, base);
});

const prompt = "Reply with exactly: OK";
const conversation = { model: "gemini-x", messages: [{ role: "user", content: prompt }], max_tokens: 64, stream: true };
const bearer = { authorization: "Bearer test-key" };
const examples = [
	[chat, "/v1/chat/completions", bearer, conversation,
		{ choices: [{ message: { content: "OK" } }] }, { choices: [{ delta: { reasoning_content: "ok" } }] }],
	[responses, "/v1/responses", bearer, { model: "gemini-x", input: prompt, max_output_tokens: 64, store: false, stream: true },
		{ output: [{ content: [{ text: "OK" }] }] }, { type: "response.output_text.delta", delta: "OK" }],
	[messages, "/v1/messages", { "x-api-key": "test-key", "anthropic-version": "2023-06-01" }, conversation,
		{ content: [{ thinking: "ok" }] }, { type: "content_block_delta", delta: { text: "OK" } }],
	[google, "/v1beta/models/gemini-x:streamGenerateContent?alt=sse", { "x-goog-api-key": "test-key" },
		{ contents: [{ role: "user", parts: [{ text: prompt }] }], generationConfig: { maxOutputTokens: 64 } },
		[{ candidates: [{ content: { parts: [{ text: "OK", thought: true }] } }] }], { candidates: [{ content: { parts: [{ text: "OK" }] } }] }],
] as const;

for (const [api, path, auth, payload, json, delta] of examples) {
	test(`${api} POST and auth`, () => {
		for (const token of [undefined, "test-key"]) {
			const { url, init } = buildTestRequest(convertRoute(current, api), "gemini-x", token);
			assert.equal(url, base + path);
			assert.equal(init.method, "POST");
			assert.equal(init.redirect, "error");
			const expected = token ? auth : api === messages ? { "anthropic-version": "2023-06-01" } : {};
			assert.deepEqual(init.headers, { "content-type": "application/json", ...expected });
			assert.deepEqual(JSON.parse(String(init.body)), payload);
		}
	});
	test(`${api} JSON and SSE require nonblank output and no later errors`, () => {
		assert.ok(hasOutput(api, JSON.stringify(json), false));
		const sse = `: hello\r\n\r\ndata: ${JSON.stringify(delta)}\r\n\r\ndata: [DONE]\r\n\r\n`;
		assert.ok(hasOutput(api, sse, true));
		for (const error of ['{"error":{}}', '{"type":"error"}', '{"type":"response.failed"}']) {
			assert.ok(!hasOutput(api, sse + `data: ${error}\n\n`, true));
		}
		for (const [other, , , , otherJson] of examples) if (api !== other) assert.ok(!hasOutput(api, JSON.stringify(otherJson), false));
		for (const raw of ["{}", "<html>", JSON.stringify(payload)]) assert.ok(!hasOutput(api, raw, false));
		assert.ok(!hasOutput(api, "data: [DONE]\n\n", true));
	});
}

test("reasoning-only events, multiple data lines and completed responses", () => {
	assert.ok(hasOutput(responses, 'data: {"type":"response.reasoning.delta",\r\ndata: "delta":"OK"}\r\n\r\n', true));
	assert.ok(hasOutput(responses, 'data: {"type":"response.completed","response":{"output":[{"summary":[{"text":"ok"}]}]}}', true));
	assert.ok(hasOutput(responses, '{"output_text":"ok"}', false));
	assert.ok(hasOutput(messages, 'data: {"type":"content_block_delta","delta":{"thinking":"OK"}}', true));
	assert.ok(!hasOutput(chat, '{"choices":[{"delta":{"content":" "}}]}', false));
});
