import test from "node:test";
import assert from "node:assert/strict";
import type { AddressInfo } from "node:net";

process.env.NEURAL_BRAIN_DB = ":memory:";
process.env.NEURAL_BRAIN_NO_LISTEN = "1";

const { app } = await import("../server/index.js");

test("/api/learn trata relações como pistas não verificadas, nunca como fatos user", async () => {
  const server = app.listen(0);
  try {
    const address = server.address() as AddressInfo;
    const base = `http://127.0.0.1:${address.port}`;

    const learn = await fetch(`${base}/api/learn`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        input: "cachorro quatro patas",
        concepts: ["cachorro", "quatro patas"],
        relations: [{ source: "cachorro", relation: "tem", target: "quatro patas" }],
      }),
    });
    assert.equal(learn.status, 200);

    const graph = await fetch(`${base}/api/knowledge/graph`).then((res) => res.json());
    assert.equal(graph.links.length, 0, "relações da API não podem virar conhecimento factual");

    const state = await fetch(`${base}/api/state`).then((res) => res.json());
    assert.ok(state.neurons.length >= 2);
    assert.ok(state.synapses.length > 0, "extremos da relação devem formar associação candidata");
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});
