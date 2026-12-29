import assert from "node:assert/strict";
import test from "node:test";
import { attempts, standard, type HeaderProfile } from "../headers.ts";
import {
	candidatesFor, discoverModels, discoveryQueue, fullCandidates, listBases, readLimitedText, RequestError,
	RESPONSE_LIMIT, testModelRow, testRequest,
} from "../request.ts";
import { routeFor, type MatchRow, type Route } from "../routing.ts";

const chat = "openai-completions";
const responses = "openai-responses";
const messages = "anthropic-messages";
const google = "google-generative-ai";

function profile(id: string, headers: Record<string, string>, scope: HeaderProfile["scope"] = "both"): HeaderProfile {
	return { id, label: id, scope, headers };
}

function rowFor(id: string, routes: Route[], profiles: HeaderProfile[] = [standard], extra: Partial<MatchRow> = {}): MatchRow {
	return {
		model: { id },
		routes,
		chosen: routes[0],
		state: "suggested",
		reason: "",
		include: true,
		draft: { profiles: profiles.filter((item) => item.id !== standard.id) },
		savedHeaders: {},
		profiles,
		profile: profiles[0],
		...extra,
	};
}

type Call = { url: string; method: string; headers: Record<string, string>; body?: string };

function mockFetch(handler: (call: Call, index: number) => Response | Promise<Response>) {
	const calls: Call[] = [];
	const fetch = (async (input: string | URL | Request, init?: RequestInit) => {
		const headers: Record<string, string> = {};
		new Headers(init?.headers).forEach((value, key) => {
			headers[key] = value;
		});
		const call: Call = {
			url: String(input),
			method: init?.method ?? "GET",
			headers,
			body: typeof init?.body === "string" ? init.body : undefined,
		};
		calls.push(call);
		return handler(call, calls.length);
	}) as typeof globalThis.fetch;
	return { fetch, calls };
}

function json(body: unknown, status = 200): Response {
	return new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
}

function sse(event: unknown): Response {
	return new Response(`data: ${JSON.stringify(event)}\n\n`, { status: 200, headers: { "content-type": "text/event-stream" } });
}

function oversizedResponse() {
	let cancelled = false;
	const stream = new ReadableStream<Uint8Array>({
		start(controller) {
			controller.enqueue(new Uint8Array(RESPONSE_LIMIT + 1));
		},
		cancel() {
			cancelled = true;
		},
	});
	return {
		response: new Response(stream, { status: 200, headers: { "content-type": "application/json" } }),
		wasCancelled: () => cancelled,
	};
}

test("discovery schedules profiles fairly across base URLs", () => {
	const route = routeFor("https://gw.test/team", chat);
	const first = profile("1", { "x-first": "1" });
	const second = profile("2", { "x-second": "2" });
	assert.deepEqual(listBases(routeFor("https://gw.test", chat)), [
		"https://gw.test", "https://gw.test/v1", "https://gw.test/v1beta",
	]);
	const queue = discoveryQueue(route, [standard, first, second]);
	assert.equal(queue.length, 6);
	assert.deepEqual(queue.slice(0, 2).map(({ base, profile }) => [base, profile.id]), [
		["https://gw.test/team", "default"],
		["https://gw.test/team/v1", "default"],
	]);
	const combos = new Set(queue.map(({ base, profile }) => `${base}|${profile.id}`));
	assert.equal(combos.size, 6);
	for (const base of listBases(route)) for (const item of [standard, first, second]) {
		assert.ok(combos.has(`${base}|${item.id}`));
	}
});

test("discovery falls back to /v1 and the alternate auth at the same URL", async () => {
	const route = routeFor("https://gw.test/team", chat);
	const { fetch, calls } = mockFetch(({ url, headers }) => {
		if (url === "https://gw.test/team/models") return json({}, 404);
		if (url === "https://gw.test/team/v1/models") {
			if (headers.authorization === "Bearer test-key") return json({}, 401);
			if (headers["x-api-key"] === "test-key" && headers["anthropic-version"] === "2023-06-01") {
				return json({ data: [{ id: "m", reasoning: true }] });
			}
		}
		return json({}, 404);
	});
	const result = await discoverModels({ route, token: "test-key", profiles: [standard], signal: new AbortController().signal, fetch });
	assert.deepEqual(result.models, [{ id: "m", reasoning: true }]);
	assert.equal(result.listBase, "https://gw.test/team/v1");
	assert.equal(result.profile, standard);
	assert.deepEqual(calls.map(({ method, url }) => `${method} ${url}`), [
		"GET https://gw.test/team/models",
		"GET https://gw.test/team/v1/models",
		"GET https://gw.test/team/v1/models",
	]);
	assert.equal(calls[0].headers.authorization, "Bearer test-key");
	assert.equal(calls[1].headers.authorization, "Bearer test-key");
	assert.equal(calls[2].headers["x-api-key"], "test-key");
	assert.equal(calls[2].headers["anthropic-version"], "2023-06-01");
});

test("discovery advances to another profile after HTTP 400 metadata failure", async () => {
	const route = routeFor("https://gw.test/metadata", chat);
	const project = profile("1", { "x-project-id": "project" }, "discovery");
	const { fetch, calls } = mockFetch(({ url, headers }) => {
		if (url === "https://gw.test/metadata/models") return json({}, 404);
		if (url === "https://gw.test/metadata/v1/models") {
			if (headers.authorization !== "Bearer test-key") return json({}, 401);
			if (headers["x-project-id"] === "project") return json({ data: [{ id: "alpha" }] });
			return json({}, 400);
		}
		return json({}, 404);
	});
	const result = await discoverModels({ route, token: "test-key", profiles: [standard, project], signal: new AbortController().signal, fetch });
	assert.equal(result.listBase, "https://gw.test/metadata/v1");
	assert.equal(result.profile, project);
	assert.equal(calls.length, 4);
	assert.equal(calls[1].headers["x-project-id"], undefined);
	assert.equal(calls[3].headers["x-project-id"], "project");
});

test("discovery stops at six GET requests and reports remaining candidates", async () => {
	const route = routeFor("https://gw.test", chat);
	const profiles = [standard, profile("1", { "x-a": "1" }), profile("2", { "x-b": "2" })];
	const { fetch, calls } = mockFetch(() => json({}, 404));
	await assert.rejects(
		discoverModels({ route, token: "test-key", profiles, signal: new AbortController().signal, fetch }),
		(error: unknown) => error instanceof RequestError && error.message === "Incomplete · Request limit reached (3 remaining)",
	);
	assert.equal(calls.length, 6);
});

test("discovery does not retry metadata profiles after an auth denial", async () => {
	const route = routeFor("https://gw.test/team", chat);
	const project = profile("1", { "x-project-id": "project" }, "discovery");
	const { fetch, calls } = mockFetch(() => json({}, 401));
	await assert.rejects(
		discoverModels({ route, token: "test-key", profiles: [standard, project], signal: new AbortController().signal, fetch }),
		(error: unknown) => error instanceof RequestError && error.message === "Incomplete · Authentication rejected (3 remaining)",
	);
	assert.equal(calls.length, 2);
	assert.equal(calls[0].url, "https://gw.test/team/models");
	assert.equal(calls[1].url, "https://gw.test/team/models");
	assert.equal(calls.some((call) => call.headers["x-project-id"]), false);
});

test("discovery reports Authentication rejected when no candidates remain", async () => {
	const route = routeFor("https://g.test", google);
	const { fetch, calls } = mockFetch(({ headers }) => {
		if (headers["x-goog-api-key"] === "test-key") return json({}, 401);
		return json({}, 401);
	});
	await assert.rejects(
		discoverModels({ route, token: "test-key", profiles: [standard], signal: new AbortController().signal, fetch }),
		(error: unknown) => error instanceof RequestError && error.message === "Authentication rejected",
	);
	assert.equal(calls.length, 2);
	assert.equal(calls[0].headers["x-goog-api-key"], "test-key");
	assert.equal(calls[1].headers.authorization, "Bearer test-key");
	assert.equal(calls[0].url, "https://g.test/v1beta/models");
});

test("discovery without a key sends one unauthenticated request per URL", async () => {
	const route = routeFor("https://gw.test/team", chat);
	const { fetch, calls } = mockFetch(() => json({}, 404));
	await assert.rejects(
		discoverModels({ route, profiles: [standard], signal: new AbortController().signal, fetch }),
		(error: unknown) => error instanceof RequestError && error.message === "/models returned HTTP 404.",
	);
	assert.equal(calls.length, 2);
	for (const call of calls) {
		assert.equal(call.headers.authorization, undefined);
		assert.equal(call.headers["x-api-key"], undefined);
		assert.equal(call.headers["x-goog-api-key"], undefined);
		assert.equal(call.headers["anthropic-version"], undefined);
	}
	const denied = mockFetch(() => json({}, 401));
	await assert.rejects(
		discoverModels({ route, profiles: [standard], signal: new AbortController().signal, fetch: denied.fetch }),
		/Incomplete · Authentication rejected/,
	);
	assert.equal(denied.calls.length, 1);
});

test("keyless Messages discovery sends anthropic-version without credentials", async () => {
	const route = routeFor("https://gw.test/team", messages);
	const { fetch, calls } = mockFetch(({ url }) => {
		if (url === "https://gw.test/team/v1/models") return json({ data: [{ id: "claude-sonnet" }] });
		return json({}, 404);
	});
	const result = await discoverModels({ route, profiles: [standard], signal: new AbortController().signal, fetch });
	assert.deepEqual(result.models, [{ id: "claude-sonnet" }]);
	assert.equal(result.listBase, "https://gw.test/team/v1");
	assert.equal(calls.length, 1);
	assert.equal(calls[0].method, "GET");
	assert.equal(calls[0].headers["anthropic-version"], "2023-06-01");
	assert.equal(calls[0].headers.authorization, undefined);
	assert.equal(calls[0].headers["x-api-key"], undefined);
	assert.equal(calls[0].headers["x-goog-api-key"], undefined);
});

test("discovery stops on 429 and falls through on invalid JSON or an empty list", async () => {
	const route = routeFor("https://gw.test", chat);
	const limited = mockFetch(() => json({}, 429));
	await assert.rejects(
		discoverModels({ route, token: "test-key", profiles: [standard], signal: new AbortController().signal, fetch: limited.fetch }),
		(error: unknown) => error instanceof RequestError && error.message === "/models returned HTTP 429.",
	);
	assert.equal(limited.calls.length, 1);

	const pages = mockFetch(({ url }) => {
		if (url === "https://gw.test/models") return new Response("<html>", { status: 200, headers: { "content-type": "text/html" } });
		if (url === "https://gw.test/v1/models") return json({ data: [] });
		if (url === "https://gw.test/v1beta/models") return json({ data: [{ id: "m" }] });
		return json({}, 404);
	});
	const result = await discoverModels({ route, token: "test-key", profiles: [standard], signal: new AbortController().signal, fetch: pages.fetch });
	assert.deepEqual(result.models, [{ id: "m" }]);
	assert.equal(result.listBase, "https://gw.test/v1beta");
	assert.equal(pages.calls.length, 3);
});

test("discovery and test output bodies are capped at one MiB and cancelled", async () => {
	const oversized = oversizedResponse();
	await assert.rejects(readLimitedText(oversized.response), /Response too large/);
	assert.equal(oversized.wasCancelled(), true);

	const route = routeFor("https://gw.test/team", chat);
	const discovery = oversizedResponse();
	const { fetch, calls } = mockFetch(() => discovery.response);
	await assert.rejects(
		discoverModels({ route, token: "test-key", profiles: [standard], signal: new AbortController().signal, fetch }),
		/Response too large/,
	);
	assert.equal(calls.length, 1);

	const row = rowFor("m", [{ api: chat, baseUrl: "https://gw.test/team/v1" }]);
	const testBody = oversizedResponse();
	const testFetch = mockFetch(() => testBody.response);
	const outcome = await testModelRow(row, "test-key", {
		signal: new AbortController().signal,
		host: "pi",
		fetch: testFetch.fetch,
	});
	assert.equal(outcome, "stop");
	assert.equal(row.reason, "Response too large");
	assert.equal(testFetch.calls.length, 1);
});

test("Messages POST follows the host authentication: Pi x-api-key, OMP Bearer", () => {
	const route = routeFor("https://gw.test/team", messages);
	const pi = testRequest(route, "claude-sonnet", "test-key", "pi");
	assert.equal(pi.url, "https://gw.test/team/v1/messages");
	assert.deepEqual(pi.init.headers, {
		"content-type": "application/json",
		"anthropic-version": "2023-06-01",
		"x-api-key": "test-key",
	});
	const omp = testRequest(route, "claude-sonnet", "test-key", "omp");
	assert.equal(omp.url, "https://gw.test/team/v1/messages");
	assert.deepEqual(omp.init.headers, {
		"content-type": "application/json",
		"anthropic-version": "2023-06-01",
		"authorization": "Bearer test-key",
	});
	const noKey = testRequest(route, "claude-sonnet", undefined, "omp");
	assert.equal((noKey.init.headers as Record<string, string>).authorization, undefined);
	assert.equal((noKey.init.headers as Record<string, string>)["x-api-key"], undefined);
	const official = testRequest(routeFor("https://api.anthropic.com", messages), "claude-sonnet", "test-key", "omp");
	assert.equal((official.init.headers as Record<string, string>)["x-api-key"], "test-key");
	assert.equal((official.init.headers as Record<string, string>).authorization, undefined);
});

test("test requests keep API payloads and non-Messages auth stable across hosts", () => {
	const cases: [Route, string, Record<string, string>, string][] = [
		[{ api: chat, baseUrl: "https://gw.test/team/v1" }, "/team/v1/chat/completions", { authorization: "Bearer test-key" }, "max_tokens"],
		[{ api: responses, baseUrl: "https://gw.test/team/v1" }, "/team/v1/responses", { authorization: "Bearer test-key" }, "max_output_tokens"],
		[{ api: google, baseUrl: "https://gw.test/team/v1beta" }, "/team/v1beta/models/gemini-x:streamGenerateContent?alt=sse", { "x-goog-api-key": "test-key" }, "generationConfig"],
	];
	for (const [route, path, auth, field] of cases) {
		for (const host of ["pi", "omp"] as const) {
			const request = testRequest(route, "gemini-x", "test-key", host);
			assert.equal(request.url, `https://gw.test${path}`);
			assert.equal(request.init.method, "POST");
			assert.equal(request.init.redirect, "error");
			const headers = request.init.headers as Record<string, string>;
			assert.equal(headers["content-type"], "application/json");
			assert.deepEqual(Object.fromEntries(Object.entries(headers).filter(([name]) => name !== "content-type")), auth);
			const payload = JSON.parse(String(request.init.body));
			if (field === "generationConfig") {
				assert.deepEqual(payload.contents, [{ role: "user", parts: [{ text: "Reply with exactly: OK" }] }]);
				assert.equal(payload.generationConfig.maxOutputTokens, 64);
			} else {
				assert.equal(payload.model, "gemini-x");
				assert.equal(payload.stream, true);
				assert.equal(payload[field], 64);
			}
		}
	}
});

test("testing tries routes in attempts order and records the winning route", async () => {
	const routes: Route[] = [
		{ api: chat, baseUrl: "https://gw.test/team/v1" },
		{ api: responses, baseUrl: "https://gw.test/team/v1" },
	];
	const row = rowFor("m", routes);
	const { fetch, calls } = mockFetch(({ url }) => {
		if (url.endsWith("/chat/completions")) return json({}, 400);
		if (url.endsWith("/responses")) return sse({ type: "response.output_text.delta", delta: "OK" });
		return json({}, 404);
	});
	const outcome = await testModelRow(row, "test-key", { signal: new AbortController().signal, host: "pi", fetch });
	assert.equal(outcome, "continue");
	assert.deepEqual(calls.map((call) => call.url), [
		"https://gw.test/team/v1/chat/completions",
		"https://gw.test/team/v1/responses",
	]);
	assert.equal(row.state, "tested");
	assert.equal(row.include, true);
	assert.equal(row.chosen.api, responses);
	assert.equal(row.profile, standard);
	assert.equal(row.reason, "Minimal prompt succeeded");
	assert.equal(JSON.parse(String(calls[1].body)).input, "Reply with exactly: OK");
});

test("testing falls back to the next metadata profile after HTTP 400", async () => {
	const route: Route = { api: chat, baseUrl: "https://gw.test/team/v1" };
	const project = profile("1", { "x-project-id": "project" }, "inference");
	const row = rowFor("alpha", [route], [standard, project]);
	const { fetch, calls } = mockFetch(({ headers }) => {
		if (headers["x-project-id"] !== "project") return json({}, 400);
		return sse({ choices: [{ delta: { content: "OK" } }] });
	});
	const outcome = await testModelRow(row, "test-key", { signal: new AbortController().signal, host: "pi", fetch });
	assert.equal(outcome, "continue");
	assert.equal(calls.length, 2);
	assert.equal(calls[0].headers["x-project-id"], undefined);
	assert.equal(calls[1].headers["x-project-id"], "project");
	assert.equal(row.state, "tested");
	assert.equal(row.profile, project);
});

test("testing caps requests at eight and reports the remaining count", async () => {
	const routes: Route[] = [
		{ api: chat, baseUrl: "https://gw.test/team/v1" },
		{ api: responses, baseUrl: "https://gw.test/team/v1" },
		{ api: messages, baseUrl: "https://gw.test/team" },
		{ api: google, baseUrl: "https://gw.test/team/v1beta" },
	];
	const profiles = [standard, profile("1", { "x-a": "1" }, "inference"), profile("2", { "x-b": "2" }, "inference")];
	const row = rowFor("m", routes, profiles);
	assert.equal(fullCandidates(row), 12);
	assert.equal(candidatesFor(row).length, attempts(routes, profiles).length);
	const { fetch, calls } = mockFetch(() => json({}, 400));
	const outcome = await testModelRow(row, "test-key", { signal: new AbortController().signal, host: "pi", fetch });
	assert.equal(outcome, "continue");
	assert.equal(calls.length, 8);
	assert.equal(row.state, "failed");
	assert.equal(row.include, false);
	assert.equal(row.reason, "Incomplete · Request limit reached (4 remaining)");
});

test("testing does not retry metadata profiles after an auth denial", async () => {
	const route: Route = { api: chat, baseUrl: "https://gw.test/team/v1" };
	const project = profile("1", { "x-project-id": "project" }, "inference");
	const row = rowFor("alpha", [route], [standard, project]);
	const { fetch, calls } = mockFetch(() => json({}, 401));
	const outcome = await testModelRow(row, "test-key", { signal: new AbortController().signal, host: "pi", fetch });
	assert.equal(outcome, "continue");
	assert.equal(calls.length, 1);
	assert.equal(calls[0].headers["x-project-id"], undefined);
	assert.equal(row.state, "failed");
	assert.equal(row.include, false);
	assert.equal(row.reason, "Incomplete · Authentication rejected (1 remaining)");
});

test("testing reports Authentication rejected when all candidates were denied", async () => {
	const route: Route = { api: chat, baseUrl: "https://gw.test/team/v1" };
	const row = rowFor("m", [route]);
	const { fetch, calls } = mockFetch(() => json({}, 401));
	await testModelRow(row, "test-key", { signal: new AbortController().signal, host: "pi", fetch });
	assert.equal(calls.length, 1);
	assert.equal(row.state, "failed");
	assert.equal(row.reason, "Authentication rejected");
});

test("testing reports the final retryable HTTP status without leaking response bodies", async () => {
	const routes: Route[] = [
		{ api: chat, baseUrl: "https://gw.test/team/v1" },
		{ api: responses, baseUrl: "https://gw.test/team/v1" },
	];
	const row = rowFor("m", routes);
	const bodyMarker = "upstream diagnostic body";
	const { fetch, calls } = mockFetch(({ url }) => {
		if (url.endsWith("/chat/completions")) return json({}, 404);
		if (url.endsWith("/responses")) {
			return new Response(JSON.stringify({ error: { message: bodyMarker } }), {
				status: 422,
				headers: { "content-type": "application/json" },
			});
		}
		return json({}, 404);
	});
	const outcome = await testModelRow(row, "test-key", { signal: new AbortController().signal, host: "pi", fetch });
	assert.equal(outcome, "continue");
	assert.equal(calls.length, 2);
	assert.equal(row.state, "failed");
	assert.equal(row.include, false);
	assert.match(row.reason, /HTTP 422/);
	assert.doesNotMatch(row.reason, new RegExp(bodyMarker));
});

test("testing tries another auth kind after denial and uses the host Messages auth", async () => {
	const routes: Route[] = [
		{ api: chat, baseUrl: "https://gw.test/team/v1" },
		{ api: messages, baseUrl: "https://gw.test/team" },
	];
	const handler = ({ url, headers }: Call) => {
		if (url.endsWith("/chat/completions")) return json({}, 401);
		if (url.endsWith("/messages")) {
			if (headers["x-api-key"] === "test-key" || headers.authorization === "Bearer test-key") {
				return sse({ type: "content_block_delta", delta: { text: "OK" } });
			}
		}
		return json({}, 401);
	};
	const pi = mockFetch(handler);
	const piRow = rowFor("m", routes);
	await testModelRow(piRow, "test-key", { signal: new AbortController().signal, host: "pi", fetch: pi.fetch });
	assert.equal(pi.calls.length, 2);
	assert.equal(pi.calls[1].headers["x-api-key"], "test-key");
	assert.equal(pi.calls[1].headers.authorization, undefined);
	assert.equal(piRow.state, "tested");
	assert.equal(piRow.chosen.api, messages);

	const omp = mockFetch(handler);
	const ompRow = rowFor("m", routes);
	await testModelRow(ompRow, "test-key", { signal: new AbortController().signal, host: "omp", fetch: omp.fetch });
	assert.equal(omp.calls.length, 1);
	assert.equal(ompRow.state, "failed");
	assert.equal(ompRow.reason, "Incomplete · Authentication rejected (1 remaining)");
});

test("testing stops on terminal HTTP errors and continues after wrong or empty output", async () => {
	const route: Route = { api: chat, baseUrl: "https://gw.test/team/v1" };
	const limitedRow = rowFor("m", [route]);
	const limited = mockFetch(() => json({}, 429));
	assert.equal(await testModelRow(limitedRow, "test-key", { signal: new AbortController().signal, host: "pi", fetch: limited.fetch }), "stop");
	assert.equal(limitedRow.reason, "HTTP 429");
	assert.equal(limited.calls.length, 1);

	const routes: Route[] = [route, { api: responses, baseUrl: "https://gw.test/team/v1" }];
	const emptyRow = rowFor("m", routes);
	const empty = mockFetch(({ url }) => {
		if (url.endsWith("/chat/completions")) return json({});
		return sse({ type: "response.output_text.delta", delta: "OK" });
	});
	assert.equal(await testModelRow(emptyRow, "test-key", { signal: new AbortController().signal, host: "pi", fetch: empty.fetch }), "continue");
	assert.equal(empty.calls.length, 2);
	assert.equal(emptyRow.state, "tested");
	assert.equal(emptyRow.chosen.api, responses);

	const wrongRow = rowFor("m", [route]);
	const wrong = mockFetch(() => sse({ type: "response.output_text.delta", delta: "OK" }));
	await testModelRow(wrongRow, "test-key", { signal: new AbortController().signal, host: "pi", fetch: wrong.fetch });
	assert.equal(wrongRow.state, "failed");
	assert.equal(wrongRow.reason, "No usable output");
});
