# Neural Artificial Life — em transformação

Ecossistema local de vida artificial em construção. O Neural Core original permanece como camada cognitiva preservada; a nova interface abre no observatório da simulação.

## Fundação atual da simulação

- Mundo persistido no SQLite existente, com cinco regiões cognitivas e recursos renováveis.
- Dez organismos iniciais com genomas individuais de dez traços delimitados.
- Scheduler central com controles de iniciar, pausar e avançar um tick; velocidade configurável pela API.
- Metabolismo com exploração e descanso condicionados a energia/curiosidade, consumo de recursos, integridade e morte.
- Reprodução com dois progenitores, combinação de traços, mutação limitada e eventos registrados.
- Adapter cognitivo conecta cada organismo a uma instância isolada da fachada pública `NeuralBrain`; experiências de exploração/descanso e snapshots são persistidos por organismo.
- Consulta individual de associações pelo endpoint `/api/life/organisms/:id/brain?cues=...` e no observatório.
- A simulação e a evolução determinística funcionam sem Ollama. Ollama permanece disponível para as funcionalidades antigas de conversa.

O que ainda não foi implementado: consolidação durante sono, cooperação/competição, avaliação evolutiva multiobjetivo, extinção de espécies, pesquisa autônoma e árvore de linhagem completa. O aprendizado associativo atual usa as rotinas existentes do Neural Core; os traços `learningRate` e `memoryConsolidation` ainda são dados genômicos e não parametrizam o Core.

### Controles da API

- `GET /api/life/world`
- `POST /api/life/start`
- `POST /api/life/pause`
- `POST /api/life/step` com `{ "count": 1 }`
- `PATCH /api/life/speed` com `{ "speedMs": 1500 }` (250–60.000 ms)

O estado atual fica em `app_state` na chave `artificial-life-world`; a simulação retoma após reinicialização quando estava em execução.

## Neural Core preservado

Rede associativa dinâmica integrada a uma LLM local via Ollama.

## Estabilização 0.3.0 — Fase 1

Esta linha de desenvolvimento prioriza integridade operacional antes de ampliar as capacidades cognitivas:

- O TypeScript do servidor e da interface é verificado separadamente antes do build.
- O servidor compilado permanece em `dist/server`; o Vite gera a interface em `dist/client`.
- `npm start` serve a interface de produção e a API a partir do mesmo processo quando o build da UI existe.
- Consultas e previsões operam sobre snapshots; não reescrevem ativações, timestamps ou históricos da rede viva.
- Relações factuais exigem trecho literal da mensagem do usuário, proveniência `user` e validação dos dois extremos. Saídas do Qwen e hipóteses não são usadas como evidência factual.
- Evidências duráveis ficam separadas do histórico curto de alterações de sinapse e são migradas/persistidas no SQLite.
- A API escuta em loopback por padrão, valida origens locais, limita JSON a 256 KB e aplica limites por IP e concorrência às operações caras.
- Modelos supervisionados candidatos, ativos e de rollback são persistidos em `app_state` no SQLite.
- Requisições de chat concorrentes com a mesma chave compartilham uma promessa de dados, nunca um objeto `Response` do Express.
- O SQLite sincroniza as tabelas de neurônios e sinapses com o snapshot atual em memória. A poda solicitada é aplicada primeiro ao estado compartilhado.
- A homeostase usada durante o registro de experiências não altera biases com base no valor sintético de presença de conceitos; a limitação de pesos continua ativa.

A versão 0.3.0 está em estabilização. Build, testes completos e validação de execução devem ser confirmados no ambiente de desenvolvimento antes de qualquer release ou merge.

## Cognitive architecture experiments

This branch adds three deliberately scoped research-inspired capabilities. They are adaptations, not complete implementations of the referenced systems:

- **OpenCog Hyperon / AtomSpace-inspired memory:** concept neurons are projected as typed atoms; only synapses with explicit relation evidence appear as typed knowledge links. Evidence provenance and relation labels are retained in a separate durable `knowledge_evidence` store, not in the short weight-change history.
- **BrainCog-inspired plasticity and structural adaptation:** explicit relations are reinforced using an evidence-dependent rule with diminishing returns. The existing bounded network growth, decay, homeostasis, and pruning mechanisms remain in place. This project does not implement spiking neurons or STDP.
- **Thousand Brains-inspired object recognition:** known objects can be matched against observed symbolic features and relations. This is structural text/feature matching, not image recognition, cortical columns, or biological reference-frame modeling.

### Knowledge endpoints

- `GET /api/knowledge/graph` — returns concept atoms and typed relation links.
- `POST /api/knowledge/recognize` — compares observed features against learned object structures without calling the LLM.

Example request:

```json
{
  "features": [
    { "relation": "tem parte", "target": "roda" },
    { "relation": "tem material", "target": "metal" }
  ]
}
```

The recognition endpoint returns matched candidates, a feature-overlap score, matched features, and missing features. A score is a structural similarity measure, not a calibrated probability.

## Segurança, limites e avaliação

- O servidor escuta em `127.0.0.1` por padrão. Esta versão rejeita configuração de bind fora de loopback; acesso remoto exige uma camada de autenticação e implantação própria.
- CORS só aceita origens locais (Vite em `localhost:5173`, mesma origem local ou `NEURAL_BRAIN_FRONTEND_ORIGIN`). CORS não é autenticação.
- O JSON de entrada é limitado a 256 KB; mensagens de chat e textos de aprendizagem, a 4.000 caracteres. Conceitos, relações e casos de avaliação também têm limites explícitos.
- A API aplica limite global de 120 requisições por minuto por IP; chat fica limitado a 30/min por IP e 2 operações simultâneas; operações pesadas usam 6/min e no máximo 2 simultâneas por processo.
- Endpoints operacionais (`/api/learn`, `/api/config`, `/api/neurons/:id`, `/api/synapses`, `/api/decay`, `/api/supervised/train|apply|rollback`) aceitam `NEURAL_BRAIN_API_TOKEN` opcional via `Authorization: Bearer` ou `x-neural-brain-token`. O chat permanece aberto como interface local do produto.
- `GET /api/state` envia um snapshot reduzido para o painel; experiências completas e evidências factuais não são serializadas em cada polling.
- `POST /api/research/evaluate` aceita de 1 a 100 casos fornecidos pelo operador e retorna uma avaliação marcada como `held_out`. Para que seja realmente independente, os casos devem permanecer separados dos dados usados no treino.
- A taxa associativa exibida na interface é um diagnóstico `in_sample` calculado sobre experiências de treinamento; não deve ser interpretada como generalização.

## Requisitos
- Node.js 22+
- Ollama instalado e em execução

## Instalação
```bash
npm install
cp .env.example .env
ollama pull qwen2.5:3b
npm run dev
```

Em outro terminal, instale o modelo de chat caso ainda não esteja disponível:
```bash
ollama pull qwen2.5:3b
```

Abra http://localhost:5173

## Como funciona o fluxo conversacional atual
1. A LLM extrai termos e preserva os sujeitos/entidades citados na mensagem.
2. Perguntas são tratadas como consultas: não criam experiências nem sinapses.
3. Mensagens declarativas passam por extração de relações direcionais; o extrator precisa fornecer um trecho literal da mensagem que contenha sujeito e objeto, e esse trecho é validado antes de aprender.
4. O núcleo cria/fortalece somente as sinapses que representam essas relações explícitas. Coocorrência de palavras e ativação simultânea não são evidência relacional.
5. Consultas de semelhança identificam as entidades citadas e procuram propriedades de saída que todos os sujeitos compartilham, usando somente relações tipadas armazenadas.
6. Se não houver evidência compartilhada no grafo, o sistema informa que ainda não aprendeu a relação em vez de pedir ao Qwen que invente uma resposta.
7. SQLite persiste neurônios, sinapses e experiências.

Todas as chamadas de aprendizado usam a mesma rotina-base, independentemente de `relations` ser omitido ou um array vazio. Coocorrências geram apenas sinapses candidatas; relações factuais dependem do caminho separado de evidência de usuário.

### Consultas relacionais
- Perguntas de comparação não são gravadas como experiências nem criam neurônios a partir de palavras sugeridas pelo extrator.
- A recuperação de propriedades compartilhadas exige que todos os sujeitos tenham uma relação tipada com o mesmo alvo.
- Perguntas sobre diferenças retornam apenas fatos direcionais registrados para cada sujeito.
- Respostas de comparação são montadas diretamente a partir do grafo; o Qwen não preenche lacunas com conhecimento pré-treinado.
- Relações antigas só são aceitas nas novas consultas quando a experiência de origem ainda está disponível e contém o trecho literal de evidência, com os dois extremos; associações antigas sem esse registro são excluídas da recuperação.
- Entidades são comparadas com normalização de acentos, artigos e plurais comuns; predicados equivalentes simples (ex.: "tem" / "possui") são agrupados.

## Limitações intencionais do MVP
- O aprendizado é associativo, não é consciência nem aprendizado geral.
- A rede não altera os pesos internos da LLM.
- Ainda não há treinamento por backpropagation: não existe uma tarefa supervisionada nem uma função de perda definida para esse grafo.
- A extração de entidades e predicados ainda depende da LLM. A validação do trecho literal reduz invenções, mas não prova que o predicado descreve corretamente o trecho; mantenha revisão das evidências.
- A primeira versão usa conceitos textuais, não embeddings semânticos. A próxima etapa é adicionar embeddings e busca por similaridade.
- A memória recuperada é contextual, não uma fonte garantida de verdade.

## Próximos passos
- Corrigir e robustecer persistência/transações.
- Embeddings locais para aproximar conceitos semanticamente semelhantes.
- UI com zoom, seleção de neurônios, força de sinapse e animação de propagação.
- Controles de feedback/recompensa e testes de retenção/generalização.


## Research Council e evolução estrutural experimental

Esta branch adiciona um módulo de pesquisa que funciona sem chamar a LLM:

- `auditNetwork()` mede densidade, componentes conectados, neurônios isolados, sinapses fracas, referências inválidas e parâmetros não finitos.
- `scoreMaskedRecovery()` mede recuperação de conceitos ocultados usando somente a propagação matemática do Neural Core.
- `previewSafePruning()` simula a remoção de sinapses fracas em cópias isoladas e só recomenda a mudança se a recuperação não piorar.
- A simulação é não destrutiva: não altera nem persiste a rede real.
- `deriveRecoveryCases()` pode gerar casos exploratórios das experiências armazenadas, mas esses casos não são uma validação independente.

### Endpoints de pesquisa

- `GET /api/research/audit`: diagnóstico estrutural.
- `POST /api/research/evolution/preview`: simula poda. Envie `cases` com `cueConcepts` e `expectedConcept` para uma avaliação independente.

Exemplo:

```json
{
  "cases": [
    { "cueConcepts": ["café", "manhã"], "expectedConcept": "energia" }
  ],
  "maxWeight": 0.01,
  "maxUses": 0,
  "protectImportance": 0.7
}
```

A prévia não aplica alterações automaticamente. Pesos pequenos não são prova de inutilidade; a decisão considera o resultado no conjunto de validação. Para resultados confiáveis, use exemplos que não participaram do treinamento.


## Discovery Lab: descoberta de hipóteses sem LLM

O Discovery Lab minera padrões observacionais A+B -> C nas experiências existentes. Ele calcula suporte, confiança, lift e surpresa informacional; depois avalia cada hipótese em um bloco temporal posterior que não participou da mineração.

- Não chama Ollama nem qualquer LLM.
- Não altera neurônios, sinapses ou experiências.
- Classifica hipóteses como `supported`, `contradicted` ou `insufficient`.
- Relações são correlações observacionais, nunca prova de causalidade.
- O dataset sintético permite testar o mecanismo antes de acumular memória real.

### Executar demonstração reproduzível

```http
POST /api/research/discovery/run
Content-Type: application/json

{ "demo": true }
```

A demonstração inclui uma associação deliberada entre `jazz` + `piano` e `improvisação`, misturada a exemplos de controle. O algoritmo deve descobrir a regra nos dados anteriores e verificar se ela se mantém nas experiências posteriores.

### Investigar a memória real

```http
POST /api/research/discovery/run
Content-Type: application/json

{
  "holdoutRatio": 0.3,
  "minAntecedentCount": 3,
  "minJointCount": 2,
  "minTestAntecedentCount": 2,
  "minLift": 1.15,
  "maxCandidates": 40
}
```

A resposta inclui métricas de treino e teste temporal. Se houver poucos dados, o relatório informa isso em vez de apresentar uma hipótese como descoberta comprovada.


## Aprendizagem orientada por conversas

O fluxo de chat segue o ciclo de conversa e aprendizagem:

1. O servidor extrai conceitos da pergunta e recupera ativações, previsões e experiências relacionadas do Neural Core.
2. Perguntas factuais/definicionais e comparações são respondidas exclusivamente com relações tipadas recuperadas do grafo; quando não há evidência, o sistema admite que ainda não aprendeu. Perguntas conversacionais abertas continuam podendo usar o Qwen.
3. A API aprende somente mensagens declarativas do usuário. Perguntas e consultas são operações de leitura e não alteram a memória factual. Se o extrator de relações falhar em uma declaração simples (por exemplo, “O Sol é uma estrela”), um fallback lexical conservador pode recuperar sujeito, predicado e objeto a partir do próprio texto literal.
4. A extração de relações recebe exclusivamente o texto do usuário. A resposta do Qwen permanece no histórico conversacional, mas não é reintroduzida como evidência ou experiência de aprendizagem.
5. O Neural Core cria sinapses candidatas por coocorrência e só registra relações tipadas quando há um trecho literal da mensagem do usuário que contenha os dois extremos.
6. A conversa e o estado neural são persistidos no SQLite; consultas usam snapshots para não alterar o estado vivo.

As verificações existentes continuam ativas: conceitos precisam estar ancorados no texto, relações factuais precisam de evidência literal, e associações por coocorrência não são promovidas a fatos. A diferença é que essas verificações não impedem o Qwen de conversar nem fazem o sistema depender de uma consulta especial apenas para perguntas comparativas.

**Proveniência:** evidência factual armazenada nesta versão é exclusivamente uma afirmação literal atribuída ao usuário. Isso comprova a origem da alegação, não sua verdade independente. Uma relação `user` não equivale a uma verificação por fonte externa; respostas do Qwen nunca são promovidas a evidência factual.

## Cognitive Evidence Engine (experimento)
Esta branch adiciona uma camada pequena de consulta e reconhecimento baseada em evidências, inspirada em mecanismos estudados nos projetos OpenCog Hyperon, BrainCog e Thousand Brains Project. Não implementa nenhum deles integralmente.

### O que foi adaptado
- **Hyperon / AtomSpace:** consulta por padrão tipado `(sujeito, relação, objeto)`, com correspondência estática e rastreabilidade até trechos literais das experiências que sustentam cada fato. Relações sem trecho verificável não entram na consulta. Não inclui MeTTa, PLN, AtomSpace distribuído ou metagraph completo.
- **Monty / Thousand Brains:** reconhecimento de entidades por evidências de canais de características independentes (ex.: estrutura, aparência, função e contexto). Cada canal avalia candidatos separadamente; os escores são combinados e a saída mantém características ausentes e suporte observado. É reconhecimento simbólico/textual, não visão computacional, exploração física, poses ou colunas corticais reais.
- **BrainCog:** prévia de desenvolvimento estrutural. Conexões fracas, pouco utilizadas e antigas podem ser sugeridas para poda; pares recorrentes ainda desconectados podem ser sugeridos para investigação/regeneração. Coocorrência nunca é promovida automaticamente a fato e a prévia não altera a rede.

### Endpoints
- `GET /api/knowledge/query?subject=cachorro&relation=tem%20caracteristica&object=pelagem` — só retorna fatos com trecho literal verificável.
- `POST /api/knowledge/recognize` e `POST /api/knowledge/recognize-evidence` — reconhecimento baseado em evidência de relações verificadas.
- `POST /api/knowledge/recognize-evidence` com `{ "features": [{ "relation": "tem cor", "target": "marrom", "channel": "appearance" }] }`
- `POST /api/research/structure/preview` para obter candidatos de poda/regeneração sem mutação.

### Validação
Os testes em `tests/` são descobertos automaticamente por `npm test`, executados pelo runner nativo do Node com isolamento padrão. O conjunto inclui verificações de proveniência, recuperação sem mutação, persistência de evidências, migrações SQLite, deduplicação, plasticidade e operações matemáticas. O lockfile está alinhado com `better-sqlite3@^11.7.0`; a aprovação final ainda depende de execução completa do CI.

## Treinamento supervisionado isolado

O Laboratório agora oferece os botões **Treinar rede neural** e **Aplicar aprendizado** para um ciclo experimental de Backpropagation em uma MLP XOR (2→4→1).

- O treinamento usa um conjunto de quatro amostras XOR; a avaliação usa quatro entradas perturbadas que não são idênticas às amostras de treino.
- A aprovação exige convergência, 100% de acurácia no holdout e perda média de validação ≤ 0,08.
- **Aplicar automaticamente quando a validação for aprovada** pode ser ativado ou desativado na interface.
- O botão manual só aplica um candidato aprovado. Há também uma ação de reversão para restaurar a versão supervisionada anterior.
- Endpoints: `GET /api/supervised/status`, `POST /api/supervised/train`, `POST /api/supervised/apply`, `POST /api/supervised/rollback` e `POST /api/supervised/predict`.
- O modelo supervisionado ativo fica isolado da memória associativa do Neural Core: seus pesos não são copiados para sinapses semânticas, nem alteram fatos ou experiências.
- Candidatos, modelo ativo e snapshot de rollback são armazenados na tabela `app_state` e restaurados quando o servidor reinicia.

## Crescimento associativo contínuo

- Cada experiência de chat pode criar sinapses associativas candidatas entre os conceitos extraídos, mesmo quando nenhuma relação factual explícita foi extraída.
- As sinapses associativas são direcionais em ambos os sentidos para permitir recuperação por pistas parciais.
- Evidências de experiências distintas fortalecem gradualmente o peso: **candidate** (uma formulação), **strengthening** (duas formulações) e **consolidated** (três ou mais formulações distintas).
- Repetir literalmente o mesmo texto não conta como nova evidência.
- O estágio associativo é derivado do histórico das sinapses e persiste junto com ele no SQLite.
- Essas conexões podem participar da propagação e das previsões associativas, mas não recebem `relationType`; portanto não entram nas consultas de fatos, no grafo de conhecimento tipado ou na propagação que exige relações explícitas.
- Relações factuais continuam exigindo extração explícita e trecho literal verificável. Uma associação consolidada significa que o caminho foi reforçado por experiências distintas, não que a relação seja uma verdade comprovada.
- O chat agora registra cada experiência e informa `associativeLearning` com sinapses criadas, reforçadas e associações recém-consolidadas.
- O crescimento por experiência é limitado a 8 pares de conceitos (até 16 sinapses direcionais), respeitando os limites globais da rede.


## Assimilação e recuperação de conceitos

A recuperação usa uma forma canônica compartilhada com o crescimento da rede:
- remove diferenças de caixa, acentos, pontuação e artigos iniciais;
- normaliza plurais portugueses comuns (por exemplo, `estrela/estrelas`, `planeta/planetas`, `radiação/radiações`);
- deduplica variantes do mesmo conceito antes de avaliar e criar pares associativos;
- preserva termos invariáveis comuns para não transformar palavras como `mais` e `depois` em falsos radicais.

A normalização lexical não é uma prova de sinonímia: termos semanticamente próximos, mas não equivalentes, continuam separados. A similaridade aproximada existente no crescimento permanece uma etapa conservadora distinta.

No chat, os diagnósticos neurais distinguem conceitos-guia encontrados, conceitos sem neurônio correspondente, neurônios realmente ativados, previsões associativas e total de neurônios distintos recuperados. Isso evita contar previsões duas vezes e evita confundir conceitos extraídos com neurônios ativados.


## Trilhas explicáveis de propagação (experimento)

A propagação associativa agora preserva caminhos desde cada conceito-semente até os conceitos alcançados:

- Cada sinal registra a sequência de IDs percorrida, a contribuição da aresta e o produto assinado dos pesos ao longo do caminho.
- Cada neurônio recuperado expõe até cinco caminhos positivos que contribuíram para alcançá-lo.
- Convergência de várias sementes preserva caminhos alternativos; ciclos não podem repetir o mesmo neurônio dentro de uma trilha.
- Tentativas bloqueadas continuam visíveis nos sinais, com o motivo do bloqueio.
- Os caminhos são diagnósticos da propagação matemática. O produto dos pesos não é probabilidade, confiança factual nem ranking calibrado de relevância.
- As trilhas são retornadas por `POST /api/chat`, `POST /api/activate` e `POST /api/learn`. No chat, os primeiros caminhos são resumidos no log `[NEURAL-TRACE]`.

Esta etapa não poda sinapses, não altera pesos e ainda não escolhe automaticamente quais associações são relevantes para a resposta. O objetivo é observar e validar os caminhos antes de desenvolver uma camada separada de ranking.

## Neural Observer — proveniência de sinapses

A primeira integração do Neural Observer acompanha a origem operacional das conexões do Neural Core, sem alterar a lógica de aprendizado:

- Sinapses novas registram se nasceram de uma relação explícita validada, de coocorrência associativa ou de criação manual.
- O registro inclui agente responsável, experiência de origem e, quando disponível, trecho literal e tipo da relação.
- A proveniência fica no histórico JSON de sinapses já persistido em SQLite; esta etapa não cria tabelas nem exige migração.
- O evento de criação é preservado no histórico mesmo quando alterações antigas são limitadas.
- Conexões anteriores à instrumentação aparecem como **origem desconhecida**. O Observer não tenta reconstruir motivos que nunca foram registrados.
- Ao selecionar uma sinapse no mapa, o inspetor mostra a origem e a trilha de alterações.

### API do Observer

- `GET /api/observer/graph` — nós, conexões, proveniência e contagem de origens conhecidas/desconhecidas.
- `GET /api/observer/synapses/:id` — detalhe e histórico de uma conexão.

A proveniência operacional não transforma coocorrência em fato: somente relações explícitas com evidência de usuário continuam elegíveis para o grafo factual.
