import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import type { AddressInfo } from "node:net";

const assistantReply =
  "Uma nebulosa é uma nuvem de gás e poeira no espaço. Algumas nebulosas são regiões onde estrelas se formam.";
const ollama = http.createServer(async (request, response) => {
  const chunks: Buffer[] = [];
  for await (const chunk of request) chunks.push(Buffer.from(chunk));
  const body = JSON.parse(Buffer.concat(chunks).toString("utf8")) as { prompt?: string };
  const prompt = body.prompt ?? "";
  let generated: string;

  if (prompt.includes("Você é a interface conversacional do Neural Brain")) {
    generated = assistantReply;
  } else if (prompt.includes("Extraia de 1 a 10 conceitos")) {
    const marker = "TEXTO NÃO CONFIÁVEL (JSON): ";
    const markerIndex = prompt.lastIndexOf(marker);
    const source = markerIndex >= 0
      ? JSON.parse(prompt.slice(markerIndex + marker.length)) as string
      : "";
    const concepts = source.startsWith("O que é a Nebulosa?")
      ? ["Nebulosa"]
      : source.includes("Uma nebulosa é")
        ? ["nebulosa", "nuvem de gás", "poeira", "espaço", "estrelas"]
        : ["nebulosa"];
    generated = JSON.stringify({ concepts });
  } else {
    generated = JSON.stringify({ relations: [] });
  }

  response.writeHead(200, { "content-type": "application/json" });
  response.end(JSON.stringify({ response: generated }));
});

await new Promise<void>((resolve) => ollama.listen(0, "127.0.0.1", resolve));
const ollamaAddress = ollama.address() as AddressInfo;
process.env.OLLAMA_URL = `http://127.0.0.1:${ollamaAddress.port}`;
process.env.NEURAL_BRAIN_DB = ":memory:";
process.env.NEURAL_BRAIN_NO_LISTEN = "1";
process.env.NEURAL_BRAIN_API_TOKEN = "";

const { app } = await import("../server/index.js");

test("pergunta factual aprende associações dos conceitos do Qwen sem promover sua resposta a fatos", async () => {
  const server = app.listen(0, "127.0.0.1");
  await new Promise<void>((resolve, reject) => {
    server.once("listening", resolve);
    server.once("error", reject);
  });
  try {
    const address = server.address() as AddressInfo;
    const base = `http://127.0.0.1:${address.port}`;
    const response = await fetch(`${base}/api/chat`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ message: "O que é a Nebulosa?" }),
    });

    assert.equal(response.status, 200);
    const result = await response.json() as {
      reply: string;
      knowledgeAcquisition: {
        assistantOutputUsedAsEvidence: boolean;
        assistantOutputUsedForAssociativeLearning: boolean;
        assistantConceptsLearned: number;
      };
      associativeLearning: { createdNeurons: number; createdSynapses: number; reinforcedSynapses: number };
    };
    assert.equal(result.reply, assistantReply, "perguntas factuais também devem ser respondidas pelo Qwen");
    assert.equal(result.knowledgeAcquisition.assistantOutputUsedAsEvidence, false);
    assert.equal(result.knowledgeAcquisition.assistantOutputUsedForAssociativeLearning, true);
    assert.ok(result.knowledgeAcquisition.assistantConceptsLearned > 0);
    assert.ok(result.associativeLearning.createdNeurons > 0, "conceitos novos da resposta devem criar neurônios");
    assert.ok(result.associativeLearning.createdSynapses > 0, "conceitos da mesma experiência devem criar sinapses candidatas");

    const stateResponse = await fetch(`${base}/api/state`);
    const state = await stateResponse.json() as {
      neurons: Array<{ label: string }>;
      synapses: Array<{ knowledgeEvidence?: unknown[]; changeHistory: Array<{ reason: string; originType?: string }> }>;
      stats: { experiences: number };
    };
    const labels = state.neurons.map((neuron) => neuron.label.toLocaleLowerCase("pt-BR"));
    for (const expected of ["nebulosa", "nuvem de gás", "poeira", "espaço", "estrelas"]) {
      assert.ok(labels.includes(expected), `deveria criar o neurônio "${expected}" a partir da resposta do Qwen`);
    }
    assert.equal(state.stats.experiences, 1, "a conversa deve ser registrada como uma experiência associativa");
    assert.ok(state.synapses.length > 0);
    for (const synapse of state.synapses) {
      assert.equal(synapse.knowledgeEvidence?.length ?? 0, 0, "coocorrência do Qwen não pode virar evidência factual");
      assert.ok(
        synapse.changeHistory.every((entry) => entry.originType === "cooccurrence"),
        "sinapses aprendidas da resposta devem permanecer identificadas como coocorrência"
      );
    }
  } finally {
    if (server.listening) {
      await new Promise<void>((resolve, reject) =>
        server.close((error) => error ? reject(error) : resolve())
      );
    }
  }
});

test("opt-in do usuário mantém fatos separados enquanto a resposta do Qwen alimenta associações", async () => {
  const server = app.listen(0, "127.0.0.1");
  await new Promise<void>((resolve, reject) => {
    server.once("listening", resolve);
    server.once("error", reject);
  });
  try {
    const address = server.address() as AddressInfo;
    const base = `http://127.0.0.1:${address.port}`;
    const response = await fetch(`${base}/api/chat`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ message: "Lembre que a nebulosa é uma nuvem de gás e poeira no espaço onde estrelas se formam.", learn: true }),
    });

    assert.equal(response.status, 200);
    const result = await response.json() as {
      knowledgeAcquisition: {
        assistantOutputUsedAsEvidence: boolean;
        assistantOutputUsedForAssociativeLearning: boolean;
        assistantConceptsLearned: number;
      };
      associativeLearning: { createdNeurons: number; createdSynapses: number; reinforcedSynapses: number };
    };
    assert.equal(result.knowledgeAcquisition.assistantOutputUsedAsEvidence, false);
    assert.equal(result.knowledgeAcquisition.assistantOutputUsedForAssociativeLearning, true);
    assert.ok(result.knowledgeAcquisition.assistantConceptsLearned > 0);
    assert.ok(
      result.associativeLearning.createdNeurons +
        result.associativeLearning.createdSynapses +
        result.associativeLearning.reinforcedSynapses > 0,
      "conceitos da nova experiência devem criar ou reforçar conexões"
    );

    const stateResponse = await fetch(`${base}/api/state`);
    const state = await stateResponse.json() as {
      neurons: Array<{ label: string }>;
      synapses: Array<{ knowledgeEvidence?: Array<{ evidenceSource: string; evidenceText: string }> }>;
      stats: { experiences: number };
    };
    const labels = state.neurons.map((neuron) => neuron.label.toLocaleLowerCase("pt-BR"));
    for (const expected of ["nebulosa", "nuvem de gás", "poeira", "espaço", "estrelas"]) {
      assert.ok(labels.includes(expected), `deveria preservar o conceito "${expected}"`);
    }
    assert.equal(state.stats.experiences, 2);
    for (const synapse of state.synapses) {
      for (const evidence of synapse.knowledgeEvidence ?? []) {
        assert.equal(evidence.evidenceSource, "user", "somente evidência do usuário pode consolidar fatos");
        assert.ok(
          !evidence.evidenceText.includes("Uma nebulosa é"),
          "o texto do Qwen nunca pode ser armazenado como evidência factual"
        );
      }
    }
  } finally {
    if (server.listening) {
      await new Promise<void>((resolve, reject) =>
        server.close((error) => error ? reject(error) : resolve())
      );
    }
  }
});

test.after(async () => {
  if (ollama.listening) {
    await new Promise<void>((resolve, reject) =>
      ollama.close((error) => error ? reject(error) : resolve())
    );
  }
});
