export interface GroundedFact {
  subject?: string;
  subjects?: string[];
  relation: string;
  object: string;
}

/** Perguntas cujo conteúdo deve vir da memória factual, não do pré-treinamento da LLM. */
export function isKnowledgeQuestion(message: string): boolean {
  const normalized = message.trim().toLocaleLowerCase("pt-BR")
    .normalize("NFD").replace(/[̀-ͯ]/g, "");
  if (/^como voce (?:esta|vai|se sente)\b/.test(normalized)) return false;

  const interrogative = /^\s*(?:o que|quem|qual|quais|quando|onde|por que|porque|quanto|quantos|quantas|defina|definicao|explique|me explique)\b/.test(normalized);
  const procedural = /^\s*como (?:funciona|funcionam|ocorre|ocorrem|acontece|acontecem|se forma|se formam|e formado|e formada|e feito|e feita|se chama)\b/.test(normalized);
  const yesNoFactual = !/^(?:voce|tu|eu)\b/.test(normalized) &&
    /^[\p{L}][\p{L}\p{N}\s-]{1,48}\s+(?:e|sao|tem|possuem|produz|produzem|orbita|orbitam|gira|giram|fica|ficam|esta|estao|foi|foram)\b.*\?$/u.test(normalized);
  return interrogative || procedural || yesNoFactual;
}

/** Perguntas factuais não consolidam relações factuais sem opt-in explícito do usuário. O crescimento associativo é independente desta política. */
export function shouldLearnFromMessage(message: string, explicitLearn = false): boolean {
  if (explicitLearn) return true;
  const normalized = message.trim().toLocaleLowerCase("pt-BR")
    .normalize("NFD").replace(/[̀-ͯ]/g, "");
  if (/\b(?:lembre(?:-se)? que|anote|anotar|memorize|aprenda que|registre que|fato:|me ensine|ensine que)\b/.test(normalized)) return true;
  return !isKnowledgeQuestion(message);
}

/**
 * Produz uma resposta factual somente com relações verificadas recuperadas do grafo.
 * Associações candidatas e conhecimento pré-treinado não são promovidos a fatos.
 */
export function buildGroundedKnowledgeReply(
  subjects: string[],
  facts: GroundedFact[]
): string {
  const uniqueFacts = [...new Map(facts.map((fact) => {
    const owners = fact.subjects?.length ? fact.subjects : [fact.subject ?? subjects[0] ?? "Conceito"];
    const key = `${owners.join("|").toLocaleLowerCase("pt-BR")}::${fact.relation.toLocaleLowerCase("pt-BR")}::${fact.object.toLocaleLowerCase("pt-BR")}`;
    return [key, { ...fact, subjects: owners }] as const;
  })).values()];

  if (uniqueFacts.length === 0) {
    const label = subjects.length ? subjects.join(", ") : "esse assunto";
    return `Ainda não aprendi fatos verificáveis sobre ${label}. Se você me ensinar uma afirmação, vou registrá-la e poderei recuperá-la em perguntas futuras.`;
  }

  const lines = uniqueFacts.slice(0, 20).map((fact) => {
    const owners = fact.subjects?.join(" + ") ?? fact.subject ?? subjects[0] ?? "Conceito";
    return `- ${owners} — ${fact.relation} → ${fact.object}`;
  });
  return `Na minha memória factual, encontrei:\n${lines.join("\n")}`;
}
