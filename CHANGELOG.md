# Changelog

## 0.3.0 — Fase 1: estabilidade e integridade

### Integridade cognitiva
- O chat não transforma respostas do Qwen em experiências ou evidências factuais; somente mensagens declarativas do usuário entram no aprendizado factual.
- Relações tipadas exigem trecho literal da mensagem do usuário contendo os dois extremos e proveniência explícita.
- Evidências factuais duráveis são armazenadas separadamente do histórico curto de alterações sinápticas e continuam recuperáveis após a poda do histórico episódico.
- Consultas, predições, avaliação holdout e ativações de leitura operam em snapshots e não alteram o estado neural persistente.
- O aprendizado usa o mesmo caminho-base quando relações são omitidas ou enviadas como array vazio; removido o refinamento legado com alvo fixo de coativação.
- Crescimento associativo por experiência reduzido para no máximo 8 pares candidatos (até 16 sinapses direcionais).

### API e operação
- API e servidor Vite vinculados a loopback; origens locais verificadas, headers básicos de segurança e JSON limitado a 256 KB.
- Limite global de requisições por IP, cota específica de chat (30/min por IP) e no máximo 2 chats em andamento simultaneamente; operações pesadas também têm limites dedicados.
- Validação e limites para mensagens, conceitos, relações, parâmetros de rede, vetores e conjuntos de avaliação.
- Nova rota `POST /api/research/evaluate` para avaliação com casos de holdout fornecidos pelo operador; métricas de treino são identificadas como `in_sample`.
- Estado do dashboard reduzido e polling desacelerado para diminuir serialização e tráfego.
- Candidatos, modelo supervisionado ativo e snapshot de rollback persistidos no SQLite.

### Persistência e qualidade
- Schema SQLite v5 com migrações para evidência durável, origem de avaliação e estado de modelos.
- Snapshot SQLite também sincroniza experiências, avaliações, exemplos de treino e histórico de perdas; exclusões em lote usam tabela temporária para evitar limite de parâmetros do SQLite.
- Lockfile alinhado à faixa da versão instalada de `better-sqlite3`.
- `npm test` descobre automaticamente todos os arquivos `*.test.ts`; removido o isolamento desativado.
- Testes de regressão cobrem proveniência, recuperação sem mutação, avaliação holdout, consistência do aprendizado e persistência de estado.

