import test from "node:test";
import assert from "node:assert/strict";
import type { AddressInfo } from "node:net";

process.env.NEURAL_BRAIN_DB = ":memory:";
process.env.NEURAL_BRAIN_NO_LISTEN = "1";
process.env.NEURAL_BRAIN_API_TOKEN = "test-only-neural-token";

const { app } = await import("../server/index.js");

test("operational API requires token and accepts both supported token headers", async () => {
  const server = app.listen(0);
  try {
    const address = server.address() as AddressInfo;
    const base = `http://127.0.0.1:${address.port}`;
    const payload = {
      input: "Cachorro tem quatro patas",
      concepts: ["cachorro", "quatro patas"],
    };

    const missing = await fetch(`${base}/api/learn`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(payload),
    });
    assert.equal(missing.status, 401, "missing token must be rejected");

    const bearer = await fetch(`${base}/api/learn`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        authorization: "Bearer test-only-neural-token",
      },
      body: JSON.stringify(payload),
    });
    assert.equal(bearer.status, 200, "valid Bearer token must be accepted");

    const customHeader = await fetch(`${base}/api/learn`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-neural-brain-token": "test-only-neural-token",
      },
      body: JSON.stringify(payload),
    });
    assert.equal(customHeader.status, 200, "valid x-neural-brain-token must be accepted");
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

test("CORS preflight allows both supported API token headers", async () => {
  const server = app.listen(0);
  try {
    const address = server.address() as AddressInfo;
    const response = await fetch(`http://127.0.0.1:${address.port}/api/learn`, {
      method: "OPTIONS",
      headers: {
        origin: "http://localhost:5173",
        "access-control-request-method": "POST",
        "access-control-request-headers": "authorization,x-neural-brain-token",
      },
    });
    assert.equal(response.status, 204);
    const allowed = response.headers.get("access-control-allow-headers")?.toLowerCase() ?? "";
    assert.match(allowed, /authorization/);
    assert.match(allowed, /x-neural-brain-token/);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});
