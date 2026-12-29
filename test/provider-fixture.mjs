import { createServer } from "node:http";

const data = [
	{ id: "qwen", input: ["text", "image"], reasoning: true },
	...["gpt-5", "claude-sonnet", "gemini-x", "fallback", "empty", "slow", "limit"].map((id) => ({ id })),
];
const chat = "/team/v1/chat/completions";
const responses = "/team/v1/responses";
const messages = "/team/v1/messages";
const google = /^\/team\/v1beta\/models\/([a-zA-Z0-9._-]+):streamGenerateContent$/;
const metadataModels = "/metadata/v1/models";
const metadataChat = "/metadata/v1/chat/completions";
let requests = 0;

function authKind(headers) {
	if (headers.authorization === "Bearer test-key") return "Bearer";
	if (headers["x-api-key"] === "test-key" && headers["anthropic-version"] === "2023-06-01") return "Messages";
	if (headers["x-goog-api-key"] === "test-key") return "Google";
	return headers.authorization || headers["x-api-key"] || headers["x-goog-api-key"] ? "invalid" : "none";
}

const server = createServer(async (req, res) => {
	const { pathname, search } = new URL(req.url, "http://127.0.0.1");
	const auth = authKind(req.headers);
	const native = pathname.match(google);
	const reply = (code, body = {}) => res.writeHead(code, { "Content-Type": "application/json" }).end(JSON.stringify(body));
	const stream = (event) => res.writeHead(200, { "Content-Type": "text/event-stream" }).end(`data: ${JSON.stringify(event)}\n\n`);
	let id = native?.[1];
	if (req.method === "POST") {
		let body = "";
		for await (const chunk of req) body += chunk;
		try {
			id ??= JSON.parse(body).model;
		} catch {
			return reply(400);
		}
	}
	const count = ++requests;
	const log = { count, method: req.method, path: pathname, auth, id };
	if (pathname.startsWith("/metadata/")) {
		log.project = req.headers["x-project-id"] !== undefined;
		log.client = req.headers["x-client-name"] !== undefined;
	}
	console.log(JSON.stringify(log));
	if (req.method === "GET") {
		if (pathname === metadataModels) {
			if (auth !== "Bearer") return reply(401);
			return req.headers["x-project-id"] === "project"
				? reply(200, { data: [{ id: "alpha" }, { id: "beta" }] }) : reply(400);
		}
		if (pathname === "/team/v1/models") return auth === "Messages" ? reply(200, { data }) : reply(401);
		if (pathname === "/team/v1beta/models") return auth === "Google"
			? reply(200, { models: [{ name: "models/gemini-x", displayName: "Gemini" }] }) : reply(401);
		return reply(404);
	}
	if (req.method === "POST" && pathname === metadataChat) {
		if (auth !== "Bearer") return reply(401);
		if (id !== "alpha" && id !== "beta") return reply(404);
		if (req.headers["x-client-name"] !== id) return reply(400);
		return stream({ choices: [{ delta: { content: "OK" } }] });
	}
	if (req.method !== "POST" || (!native && ![chat, responses, messages].includes(pathname))) return reply(404);
	const accepted = native ? auth === "Google" : pathname === messages ? auth === "Messages" || auth === "Bearer" : auth === "Bearer";
	if (!accepted) return reply(401);
	if (id === "limit") return reply(429);
	if (id === "empty") return reply(200);
	if (id === "slow") {
		const timer = setTimeout(() => reply(200), 20_000);
		res.on("close", () => {
			clearTimeout(timer);
			if (!res.writableEnded) console.log(JSON.stringify({ count, cancelled: true }));
		});
		return;
	}
	if (id === "qwen" && pathname === chat) return stream({ choices: [{ delta: { reasoning_content: "OK" } }] });
	if ((id === "gpt-5" || id === "fallback") && pathname === responses) return stream({ type: "response.output_text.delta", delta: "OK" });
	if (id === "claude-sonnet" && pathname === messages) return stream({ type: "content_block_delta", delta: { text: "OK" } });
	if (id === "gemini-x" && native && search === "?alt=sse") return stream({ candidates: [{ content: { parts: [{ text: "OK" }] } }] });
	return reply(404);
});

server.listen(0, "127.0.0.1", () => console.log(`http://127.0.0.1:${server.address().port}/team`));
