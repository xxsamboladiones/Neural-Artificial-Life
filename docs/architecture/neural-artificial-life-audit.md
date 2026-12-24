# Auditoria e plano: Neural Artificial Life

## Escopo e estado inicial

Auditoria realizada sobre a branch `development`, com árvore de trabalho inicialmente contendo uma alteração alheia em `package-lock.json` (`hasInstallScript` em `better-sqlite3`). Essa alteração foi preservada. O repositório está na versão `0.3.0`; ainda não existe implementação de simulação de vida artificial.

## Arquitetura encontrada

- **Neural Core:** `src/core/neural-core/` contém aprendizado associativo, propagação, plasticidade, crescimento dinâmico, memória associativa, evidência, descoberta, pesquisa estrutural, backpropagation e redes/perceptrons. `src/core/brain.ts` é a fachada `NeuralBrain`; `LearningEngine` mantém o estado cognitivo em memória.
- **Memória da plataforma:** `src/platform/` separa domínio, casos de uso e portas de repositório. A implementação SQLite está em `src/adapters/storage/sqlite/`, com memórias privadas/compartilhadas, evidências, relações, eventos de aprendizagem e auditoria.
- **Persistência principal:** `server/store.ts` usa `better-sqlite3`, WAL, migração transacional versionada (schema 5), backup antes de migrações antigas e persistência do snapshot Neural Brain. Também guarda conversas, avaliações e estado da aplicação. O schema da plataforma é idempotente e separado.
- **API e processo:** `server/index.ts` expõe API Express e estado da rede; `server/platform-api.ts` implementa API da plataforma. `server/request-guards.ts` aplica limites de requisição. O servidor e a UI têm verificações TypeScript separadas.
- **Ollama:** `server/ollama.ts` centraliza chamadas. O timeout de transporte está explicitamente desabilitado. Chat e algumas extrações dependem do Ollama; não existe ainda caminho de simulação independente dele.
- **Interface:** React/Vite em `src/ui/`; `App.tsx`, `PlatformStudio.tsx`, `NeuralMap.tsx`, `ExperimentLab.tsx` e componentes de gráficos observam e operam o Neural Brain e a plataforma. Ainda não há observatório de população.
- **Testes:** 21 arquivos `*.test.ts`, descobertos por `scripts/run-tests.mjs` com runner nativo do Node e `tsx`.

## Componentes a preservar

Preservar sem reescrita `src/core/neural-core/`, a fachada e contratos públicos de `NeuralBrain`, os repositórios/serviços de memória, a persistência atual, as rotas existentes e a UI atual. O Core guarda uma rede compartilhada em cada instância; isolamento cognitivo por organismo ainda não foi implementado. A futura integração deve ocorrer por `OrganismBrainAdapter`, usando API pública do Core e contexto próprio, sem acesso do Evolution Engine às tabelas internas.

## Infraestrutura reutilizável

- SQLite existente, WAL, transações `better-sqlite3`, `schema_meta` e `app_state`.
- Limites de API, worker/rotinas compartilhadas do Ollama e extração de conceitos já centralizada.
- Tipos e convenções de identificadores/eventos da plataforma podem orientar novos domínios, mas não representam por si só entidades de mundo ou linhagem.
- Vite, React e os padrões de teste atuais.

## Lacunas e riscos

1. Não há `simulation`, `life`, `evolution`, scheduler, mundo, genoma ou ciclo de vida.
2. O Neural Core é uma rede única e não oferece atualmente namespaces/contextos cognitivos por organismo; criar uma rede por organismo sem limites também elevaria o uso de memória.
3. `BrainStore.saveState` sincroniza tabelas principais a partir de snapshots. Novos dados de simulação devem usar tabelas próprias e transações próprias; não podem ser adicionados ao snapshot destrutivo do Core.
4. Migrações de Core e da plataforma compartilham `schema_meta`, mas usam chaves de versão distintas. Uma migração da simulação deve ter chave própria e ser idempotente, sem assumir exclusividade da tabela.
5. A dependência do Ollama existe em funcionalidades cognitivas/conversacionais. Vida determinística e persistência precisam funcionar sem chamadas ao modelo.
6. Não há política de retenção/checkpoint para estado de simulação nem contrato atual de start/pause/resume/stop.
7. A interface mostra dados reais da rede, mas não há dados de ecossistema a apresentar.
8. O brief requer implementar progressivamente; alegações de aprendizado, evolução ou autonomia devem corresponder a mecanismo já funcional e observável.

## Implementação iniciada após a auditoria

A solicitação seguinte explicitou uma reformulação total. O trabalho passou da documentação à fundação funcional, mantendo o Neural Core existente:

- `src/simulation/life-world.ts` implementa mundo determinístico com seed, cinco regiões, recursos renováveis limitados, dez genomas diferentes, metabolismo, exploração/descanso condicionados ao estado, fitness local, reprodução, combinação de genomas, mutação limitada e eventos de nascimento/morte.
- `src/life/organism-brain-adapter.ts` encapsula uma instância da fachada pública `NeuralBrain` por organismo. Experiências observadas são aprendidas no contexto privado, snapshots são persistidos sob uma chave SQLite própria por organismo e recall associativo fica disponível na API/UI. O Evolution Engine continua sem acesso às tabelas internas do Core.
- `server/index.ts` restaura o mundo do `app_state` SQLite, persiste cada tick e oferece endpoints para consultar, iniciar, pausar, avançar ticks e ajustar velocidade. O processo retoma um mundo salvo como em execução. Não depende do Ollama.
- `src/ui/LifeObservatory.tsx` e a aba inicial “Vida Artificial” apresentam população, gerações, espécies, recursos e eventos reais. O nome e título do produto foram atualizados.
- `tests/life-world.test.ts` e `tests/organism-brain-adapter.test.ts` cobrem diversidade da população inicial, determinismo, reprodução/herança, operação sem Ollama, isolamento cognitivo e restauração de snapshots.

Esta é uma fundação, não a conclusão do ecossistema completo. O estado da simulação e snapshots cerebrais usam `app_state` e ainda não migraram para entidades/tabelas próprias. Cooperação, competição, adaptação de espécies com critério de seleção, linhagens auditáveis detalhadas, pesquisa autônoma e consolidação durante sono ainda faltam. O aprendizado associativo usa o mecanismo real do Neural Core, isolado por organismo. `learningRate` e `memoryConsolidation` são traços genômicos registrados, mas ainda não parametrizam o Core. O scheduler é central e limitado a um temporizador por mundo.

## Verificação de base

- Baseline antes da implementação: `npm test`, **104 testes passaram, 0 falharam**, 16 suites.
- Após a primeira implementação: `npm test`, **108 testes passaram, 0 falharam**, 16 suites.
- Após a integração do adapter cognitivo: `npm test`, **110 testes passaram, 0 falharam**, 16 suites.
- `npm run build`: as duas etapas `tsc` passaram. A etapa Vite falhou no carregador padrão do esbuild com `Cannot read directory "../../..": Access is denied` ao carregar `vite.config.ts`. Executar o mesmo build Vite com `--configLoader runner` passou (1.581 módulos transformados), confirmando o build da UI com o carregador alternativo.
- Não foi alterado código de produção nesta auditoria.

## Plano e sequência

1. **Fase 0 — Auditoria e proteção (esta entrega):** documentar arquitetura, limites, riscos, estado inicial e critérios de aceite; manter a branch `development` e alterações preexistentes; obter baseline de testes/build.
2. **Fase 1 — Simulation Foundation:** contratos e migração aditiva para mundo/regiões/recursos/eventos/checkpoints; scheduler central determinístico com limites e controle de estado; persistência transacional e recuperação.
3. **Fase 2 — Organism System:** organismos, genomas validados, necessidades/metabolismo e escolha de ação dirigida por estado; população inicial configurável em dez.
4. **Fase 3 — Cognitive Life:** adapter por organismo, isolamento verificável e integração apenas por APIs públicas do Core; não declarar capacidades cognitivas ausentes.
5. **Fase 4 — Autonomous Research:** fila limitada, coleta e evidências com proveniência, avaliação e tratamento de indisponibilidade externa.
6. **Fase 5 — Evolution Engine:** reprodução, herança, mutação reproduzível, fitness multiobjetivo, espécies, linhagens e extinção.
7. **Fase 6 — Ecosystem:** cooperação/competição e eventos ambientais com consequências mensuráveis.
8. **Fase 7 — Life Observatory:** páginas de organismo e métricas derivadas dos registros reais.

Para cada fase, definir contratos, impacto de persistência e aceite antes de codificar; rodar regressão e build após a implementação. Fases posteriores não devem mascarar falhas anteriores.

## Critérios objetivos para concluir a Fase 0

- Auditoria cobre Core, memória/evidências/aprendizado/propagação/descoberta/pesquisa, API, SQLite, UI, testes e Ollama.
- Branch confirmada como `development`; nenhuma alteração preexistente descartada ou incorporada sem relação com a auditoria.
- Baseline de teste registrado com contagem e falhas; resultado de build e bloqueios registrados separadamente.
- Plano incremental e riscos de integração/persistência registrados.
- Nenhuma reescrita ou funcionalidade anunciada sem implementação e evidência.

Os critérios da auditoria estão atendidos. O build de produção completo após as mudanças passou ao usar o carregador alternativo do Vite; o comando padrão ainda encontra a restrição de acesso do esbuild neste ambiente. As próximas etapas de implementação seguem abertas conforme as lacunas acima.
