import test from "node:test";
import assert from "node:assert/strict";
import type { AddressInfo } from "node:net";

process.env.NEURAL_BRAIN_DB = ":memory:";
process.env.NEURAL_BRAIN_NO_LISTEN = "1";
process.env.NEURAL_BRAIN_API_TOKEN = "";

const { app } = await import("../server/index.js");

test("gerencia sinapses no contexto do neurônio: editar, desfazer e excluir", async () => {
  const server = app.listen(0, "127.0.0.1");
  await new Promise<void>((resolve, reject) => {
    server.once("listening", resolve);
    server.once("error", reject);
  });

  try {
    const address = server.address() as AddressInfo;
    const base = `http://127.0.0.1:${address.port}`;
    const request = async (
      path: string,
      method: string,
      body?: unknown,
      extraHeaders: Record<string, string> = {},
    ) => {
      const response = await fetch(`${base}${path}`, {
        method,
        headers: { "content-type": "application/json", ...extraHeaders },
        ...(body === undefined ? {} : { body: JSON.stringify(body) }),
      });
      return {
        response,
        data: await response.json() as Record<string, any>,
      };
    };

    const learned = await request("/api/learn", "POST", {
      input: "Alpha e Beta aparecem juntos.",
      concepts: ["Alpha", "Beta"],
    });
    assert.equal(learned.response.status, 200);

    const initialState = await request("/api/state", "GET");
    const alpha = initialState.data.neurons.find((neuron: { label: string }) => neuron.label === "Alpha");
    const beta = initialState.data.neurons.find((neuron: { label: string }) => neuron.label === "Beta");
    assert.ok(alpha && beta, "os dois neurônios devem existir");

    const created = await request("/api/synapses", "POST", {
      sourceId: alpha.id,
      targetId: beta.id,
      weight: 0.35,
    });
    assert.equal(created.response.status, 200);
    const synapseId = created.data.synapse.id as string;
    const originalWeight = created.data.synapse.weight as number;

    // A preflight do Vite (5173) para a API (3001) precisa permitir DELETE.
    const preflight = await fetch(`${base}/api/synapses/${synapseId}`, {
      method: "OPTIONS",
      headers: {
        Origin: "http://localhost:5173",
        "Access-Control-Request-Method": "DELETE",
        "Access-Control-Request-Headers": "authorization",
      },
    });
    assert.equal(preflight.status, 204);
    assert.match(preflight.headers.get("access-control-allow-methods") ?? "", /DELETE/);

    process.env.NEURAL_BRAIN_API_TOKEN = "test-operator-token";
    const unauthorized = await request(`/api/synapses/${synapseId}`, "PATCH", { weight: -0.75 });
    assert.equal(unauthorized.response.status, 401, "a proteção por token deve continuar ativa");

    const auth = { authorization: "Bearer test-operator-token" };
    const invalid = await request(`/api/synapses/${synapseId}`, "PATCH", { weight: "não é número" }, auth);
    assert.equal(invalid.response.status, 400);

    const edited = await request(`/api/synapses/${synapseId}`, "PATCH", { weight: -0.75 }, auth);
    assert.equal(edited.response.status, 200);
    assert.equal(edited.data.synapse.weight, -0.75);
    assert.equal(edited.data.synapse.changeHistory[0].reason, "manual_edit");

    const undone = await request(`/api/synapses/${synapseId}/undo`, "POST", undefined, auth);
    assert.equal(undone.response.status, 200);
    assert.equal(undone.data.synapse.weight, originalWeight);
    assert.equal(undone.data.synapse.changeHistory[0].reason, "undo:manual_edit");

    const repeatedUndo = await request(`/api/synapses/${synapseId}/undo`, "POST", undefined, auth);
    assert.equal(repeatedUndo.response.status, 409, "não deve desfazer a mesma alteração duas vezes");

    const deleted = await request(`/api/synapses/${synapseId}`, "DELETE", undefined, auth);
    assert.equal(deleted.response.status, 200);
    assert.equal(deleted.data.deletedSynapse.id, synapseId);

    const finalState = await request("/api/state", "GET");
    assert.ok(
      !finalState.data.synapses.some((synapse: { id: string }) => synapse.id === synapseId),
      "a sinapse excluída não deve permanecer na rede persistida",
    );

    const missing = await request(`/api/synapses/${synapseId}`, "DELETE", undefined, auth);
    assert.equal(missing.response.status, 404);

    // Uma conexão nova sem histórico deve ser removida pela ação Desfazer.
    const isolated = await request("/api/learn", "POST", {
      input: "Gamma foi introduzido isoladamente.",
      concepts: ["Gamma"],
    }, auth);
    assert.equal(isolated.response.status, 200);
    const stateWithGamma = await request("/api/state", "GET");
    const gamma = stateWithGamma.data.neurons.find((neuron: { label: string }) => neuron.label === "Gamma");
    assert.ok(gamma, "o neurônio Gamma deve existir");

    const freshConnection = await request("/api/synapses", "POST", {
      sourceId: alpha.id,
      targetId: gamma.id,
      weight: 0.04,
    }, auth);
    assert.equal(freshConnection.response.status, 200);
    assert.equal(freshConnection.data.synapse.changeHistory[0].reason, "created:manual");
    assert.equal(freshConnection.data.synapse.changeHistory[0].originType, "manual");

    const observerGraph = await request("/api/observer/graph", "GET");
    assert.equal(observerGraph.response.status, 200);
    const observedEdge = observerGraph.data.edges.find((edge: { id: string }) => edge.id === freshConnection.data.synapse.id);
    assert.ok(observedEdge, "o Observer deve expor a conexão recém-criada");
    assert.equal(observedEdge.origin, "manual");
    assert.equal(observedEdge.originKnown, true);

    const undoneCreation = await request(
      `/api/synapses/${freshConnection.data.synapse.id}/undo`,
      "POST",
      undefined,
      auth,
    );
    assert.equal(undoneCreation.response.status, 200);
    assert.equal(undoneCreation.data.removedConnection, true);

    const afterUndoCreation = await request("/api/state", "GET");
    assert.ok(
      !afterUndoCreation.data.synapses.some((synapse: { id: string }) => synapse.id === freshConnection.data.synapse.id),
      "desfazer uma conexão sem histórico deve removê-la da rede persistida",
    );

    process.env.NEURAL_BRAIN_API_TOKEN = "";
  } finally {
    if (server.listening) {
      await new Promise<void>((resolve, reject) =>
        server.close((error) => error ? reject(error) : resolve())
      );
    }
  }
});
