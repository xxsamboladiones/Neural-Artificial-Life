import test from "node:test";
import assert from "node:assert/strict";
import type { AddressInfo } from "node:net";

process.env.NEURAL_BRAIN_DB = ":memory:";
process.env.NEURAL_BRAIN_NO_LISTEN = "1";
process.env.NEURAL_BRAIN_API_TOKEN = "operator-token";

const { app } = await import("../server/index.js");

function listen() {
  const server = app.listen(0, "127.0.0.1");
  return new Promise<{ base: string; close: () => Promise<void> }>((resolve, reject) => {
    server.once("listening", () => resolve({
      base: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
      close: () => new Promise<void>((done, fail) => server.close((error) => error ? fail(error) : done())),
    }));
    server.once("error", reject);
  });
}
const json = (body: unknown) => ({ "content-type": "application/json" });

test("platform v1 exige credencial, emite tokens por agente e isola identidades", async () => {
  const { base, close } = await listen();
  try {
    const operator = { authorization: "Bearer operator-token" };
    const anonymous = await fetch(`${base}/api/v1/bootstrap`);
    assert.equal(anonymous.status, 401, "bootstrap sem credencial deve falhar");

    const boot = await fetch(`${base}/api/v1/bootstrap`, { method: "POST", headers: operator });
    assert.equal(boot.status, 200);
    const setup = await boot.json() as {
      workspace: { id: string };
      agents: Array<{ id: string; kind: string; name: string }>;
      issuedCredentials: Array<{ agentId: string; token: string }>;
    };
    const tokenByAgent = new Map(setup.issuedCredentials.map((item) => [item.agentId, item.token]));
    const orchestrator = setup.agents.find((agent) => agent.kind === "orchestrator")!;
    const researcher = setup.agents.find((agent) => agent.kind === "researcher")!;
    const orchestratorHeaders = { ...json(), "x-neural-brain-agent-token": tokenByAgent.get(orchestrator.id)! };
    const researcherHeaders = { ...json(), "x-neural-brain-agent-token": tokenByAgent.get(researcher.id)! };

    const forged = await fetch(`${base}/api/v1/workspaces/${setup.workspace.id}/memories`, {
      method: "POST", headers: researcherHeaders,
      body: JSON.stringify({ agentId: orchestrator.id, kind: "semantic", scope: "agent_private", content: "forjado" }),
    });
    assert.equal(forged.status, 403, "token de agente não pode assumir outro agentId");

    const evidence = await fetch(`${base}/api/v1/workspaces/${setup.workspace.id}/evidence`, {
      method: "POST", headers: orchestratorHeaders,
      body: JSON.stringify({ sourceType: "user", sourceId: "operator-fact", excerpt: "Fato verificado pelo operador." }),
    });
    assert.equal(evidence.status, 201);
    const evidenceBody = await evidence.json() as { id: string };

    const shared = await fetch(`${base}/api/v1/workspaces/${setup.workspace.id}/memories`, {
      method: "POST", headers: orchestratorHeaders,
      body: JSON.stringify({ kind: "semantic", scope: "workspace_shared", content: "Fato compartilhado aceito", evidenceIds: [evidenceBody.id] }),
    });
    assert.equal(shared.status, 201);
    const sharedMemory = await shared.json() as { id: string; status: string };
    assert.equal(sharedMemory.status, "candidate");

    const beforeReview = await fetch(`${base}/api/v1/workspaces/${setup.workspace.id}/memories?agentId=${researcher.id}`, { headers: researcherHeaders });
    const beforeBody = await beforeReview.json() as { memories: Array<{ id: string }> };
    assert.equal(beforeBody.memories.some((memory) => memory.id === sharedMemory.id), false, "candidata não deve aparecer no recall padrão");

    const deniedReview = await fetch(`${base}/api/v1/workspaces/${setup.workspace.id}/memories/${sharedMemory.id}/review`, {
      method: "PATCH", headers: researcherHeaders, body: JSON.stringify({ status: "accepted" }),
    });
    assert.equal(deniedReview.status, 403, "agente sem memory:review não pode aprovar");

    const review = await fetch(`${base}/api/v1/workspaces/${setup.workspace.id}/memories/${sharedMemory.id}/review`, {
      method: "PATCH", headers: orchestratorHeaders, body: JSON.stringify({ status: "accepted" }),
    });
    assert.equal(review.status, 200);

    const afterReview = await fetch(`${base}/api/v1/workspaces/${setup.workspace.id}/memories?agentId=${researcher.id}`, { headers: researcherHeaders });
    const afterBody = await afterReview.json() as { memories: Array<{ id: string; status: string }> };
    assert.ok(afterBody.memories.some((memory) => memory.id === sharedMemory.id && memory.status === "accepted"));
  } finally {
    await close();
  }
});
