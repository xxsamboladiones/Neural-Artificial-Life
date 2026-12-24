import { describe, it } from "node:test";
import assert from "node:assert/strict";
import {
  LearningEngine,
  getAssociativeConnectionStage,
  predictAssociatedConcepts,
  queryKnowledgeFacts,
  ensureConceptNeuron,
  findNeuronByLabel,
  normalizeConceptLabel,
} from "../src/core/neural-core/index.js";

describe("Crescimento associativo por experiências", () => {
  it("cria sinapses candidatas, fortalece com experiências distintas e não cria fatos", () => {
    const engine = new LearningEngine();
    const concepts = ["Minecraft", "jogo", "computador"];

    engine.processExperience("Minecraft é um jogo de computador.", concepts, []);
    const minecraft = engine.state.neurons.find((n) => n.label === "Minecraft");
    const game = engine.state.neurons.find((n) => n.label === "jogo");
    assert.ok(minecraft && game);

    let edge = engine.state.synapses.find(
      (s) => s.source_id === minecraft.id && s.target_id === game.id
    );
    assert.ok(edge, "a primeira experiência deve criar a sinapse candidata");
    const creation = edge.changeHistory.find((entry) => entry.reason === "created:cooccurrence");
    assert.ok(creation, "a origem da sinapse deve ser registrada no momento da criação");
    assert.equal(creation.originType, "cooccurrence");
    assert.equal(creation.actor, "learning_engine");
    assert.equal(creation.sourceExperienceId, engine.state.experiences[0]?.id);
    assert.equal(getAssociativeConnectionStage(edge), "candidate");
    const firstWeight = edge.weight;

    engine.processExperience("Minecraft também aparece em jogos digitais e computadores.", concepts, []);
    assert.equal(getAssociativeConnectionStage(edge), "strengthening");
    assert.ok(edge.weight > firstWeight);

    engine.processExperience("No computador, eu jogo Minecraft.", concepts, []);
    assert.equal(getAssociativeConnectionStage(edge), "consolidated");

    const evidenceCount = edge.changeHistory.filter((entry) =>
      entry.reason.startsWith("association:") && entry.evidenceText
    ).length;
    engine.processExperience("No computador, eu jogo Minecraft.", concepts, []);
    const afterDuplicateCount = edge.changeHistory.filter((entry) =>
      entry.reason.startsWith("association:") && entry.evidenceText
    ).length;
    assert.equal(afterDuplicateCount, evidenceCount, "texto repetido não deve contar como nova evidência");

    const facts = queryKnowledgeFacts(
      engine.state.neurons,
      engine.state.synapses,
      engine.state.experiences,
      { subject: "Minecraft" }
    );
    assert.deepEqual(facts, [], "associação consolidada não deve virar fato tipado");

    const associative = predictAssociatedConcepts(
      engine.state.neurons, engine.state.synapses, ["Minecraft"], 5, false
    );
    const factualOnly = predictAssociatedConcepts(
      engine.state.neurons, engine.state.synapses, ["Minecraft"], 5, true
    );
    assert.ok(associative.some((item) => item.label === "jogo"));
    assert.deepEqual(factualOnly, [], "sinapses candidatas não entram na propagação factual");
  });


  it("registra a proveniência de uma sinapse criada por relação explícita", () => {
    const engine = new LearningEngine();
    engine.processExperience(
      "A Terra orbita o Sol.",
      ["Terra", "Sol"],
      [{
        source: "Terra",
        relation: "orbita",
        target: "Sol",
        evidenceText: "A Terra orbita o Sol.",
        evidenceSource: "user",
      }],
    );

    const earth = engine.state.neurons.find((neuron) => neuron.label === "Terra");
    const sun = engine.state.neurons.find((neuron) => neuron.label === "Sol");
    assert.ok(earth && sun);
    const edge = engine.state.synapses.find((synapse) =>
      synapse.source_id === earth.id && synapse.target_id === sun.id
    );
    assert.ok(edge);
    const creation = edge.changeHistory.find((entry) => entry.reason === "created:explicit_relation");
    assert.ok(creation);
    assert.equal(creation.originType, "explicit_relation");
    assert.equal(creation.relationType, "orbita");
    assert.equal(creation.evidenceSource, "user");
    assert.equal(creation.evidenceText, "A Terra orbita o Sol.");
    assert.equal(creation.sourceExperienceId, engine.state.experiences[0]?.id);
  });

  it("assimila variações de singular, plural, acentos e artigos sem fundir conceitos distintos", () => {
    const neurons = new LearningEngine().state.neurons;
    const star = ensureConceptNeuron(neurons, "estrela").neuron;
    const planet = ensureConceptNeuron(neurons, "planeta").neuron;
    const radiation = ensureConceptNeuron(neurons, "radiação").neuron;
    const sun = ensureConceptNeuron(neurons, "sol").neuron;
    const sound = ensureConceptNeuron(neurons, "som").neuron;

    assert.ok(star && planet && radiation && sun && sound);
    assert.equal(findNeuronByLabel(neurons, "as estrelas")?.id, star.id);
    assert.equal(findNeuronByLabel(neurons, "planetas")?.id, planet.id);
    assert.equal(findNeuronByLabel(neurons, "radiacao")?.id, radiation.id);
    assert.equal(findNeuronByLabel(neurons, "o sol")?.id, sun.id);
    assert.notEqual(findNeuronByLabel(neurons, "som")?.id, sun.id);
    assert.equal(normalizeConceptLabel("A radiação"), normalizeConceptLabel("radiações"));
    assert.equal(normalizeConceptLabel("mais"), "mais");
    assert.equal(ensureConceptNeuron(neurons, "mais").neuron, null);
  });

  it("bloqueia frases inteiras e fragmentos de outro alfabeto na criação de neurônios", () => {
    const neurons = new LearningEngine().state.neurons;

    assert.equal(ensureConceptNeuron(neurons, "O Sol é uma estrela").neuron, null);
    assert.equal(ensureConceptNeuron(neurons, "gás巨星").neuron, null);
    assert.ok(ensureConceptNeuron(neurons, "Via Láctea").neuron);
    assert.ok(ensureConceptNeuron(neurons, "nuvem de gás").neuron);
  });

  it("ativa e prevê neurônios existentes usando rótulos no plural", () => {
    const engine = new LearningEngine();
    engine.processExperience("A estrela ilumina o planeta.", ["estrela", "planeta"], []);
    const star = engine.state.neurons.find((neuron) => neuron.label === "estrela");
    assert.ok(star);

    const activation = engine.activateByLabels(["estrelas"], 0);
    assert.ok(activation.activated.some((neuron) => neuron.id === star.id));
    const predictions = predictAssociatedConcepts(
      engine.state.neurons,
      engine.state.synapses,
      ["planetas"],
      5,
      false
    );
    assert.ok(predictions.some((prediction) => prediction.label === "estrela"));
  });

  it("deduplica variantes do mesmo conceito antes de criar associações", () => {
    const engine = new LearningEngine();
    engine.processExperience("Estrela e estrelas em uma frase.", ["estrela", "estrelas", "a estrela"], []);
    assert.equal(engine.state.neurons.filter((neuron) => normalizeConceptLabel(neuron.label) === "estrela").length, 1);
    assert.equal(engine.state.experiences[0].concepts.length, 1);
  });

  it("não cria sinapses para uma experiência com apenas um conceito", () => {
    const engine = new LearningEngine();
    engine.processExperience("Música.", ["Música"], []);
    assert.equal(engine.state.neurons.length, 1);
    assert.equal(engine.state.synapses.length, 0);
  });
});
