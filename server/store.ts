import fs from "node:fs";
import Database from "better-sqlite3";
import {
  DEFAULT_NETWORK_CONFIG,
  type BrainState,
  type EvaluationRecord,
  type Experience,
  type LossHistoryEntry,
  type NetworkConfig,
  type Neuron,
  type StoredTrainingExample,
  type Synapse,
} from "../src/core/neural-core/index.js";

const CURRENT_SCHEMA_VERSION = 5;

export interface ConversationRecord {
  id: string;
  title: string;
  summary: string;
  created_at: string;
  updated_at: string;
}

export interface ChatMessageRecord {
  id: string;
  conversation_id: string;
  role: "user" | "assistant";
  content: string;
  concepts: string[];
  timestamp: string;
  message_index: number;
  request_id: string | null;
}

export class BrainStore {
  readonly db: Database.Database;
  readonly dbPath: string;

  constructor(dbPath = "neural-brain.sqlite") {
    this.dbPath = dbPath;
    this.db = new Database(dbPath);
    this.db.pragma("journal_mode = WAL");
    this.migrate();
  }

  private createBackupIfNeeded(fromVersion: number): void {
    if (this.dbPath === ":memory:" || !fs.existsSync(this.dbPath)) return;
    const stamp = new Date().toISOString().replace(/[:.]/g, "-");
    const backupPath = `${this.dbPath}.bak-v${fromVersion}-${stamp}`;
    try {
      this.db.pragma("wal_checkpoint(TRUNCATE)");
      fs.copyFileSync(this.dbPath, backupPath);
    } catch {
      // Se o backup falhar por permissão, não interrompe se o arquivo ainda estiver sendo criado
    }
  }

  private getColumnNames(table: string): Set<string> {
    const rows = this.db.prepare(`PRAGMA table_info(${table})`).all() as Array<{
      name: string;
    }>;
    return new Set(rows.map((r) => r.name));
  }

  private migrate(): void {
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS schema_meta (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
      );
    `);

    const versionRow = this.db
      .prepare("SELECT value FROM schema_meta WHERE key = 'version'")
      .get() as { value: string } | undefined;

    const existingNeuronsTable = this.db
      .prepare(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='neurons'"
      )
      .get();

    const currentVersion = versionRow
      ? Number(versionRow.value)
      : existingNeuronsTable
        ? 1
        : 0;

    if (currentVersion > 0 && currentVersion < CURRENT_SCHEMA_VERSION) {
      this.createBackupIfNeeded(currentVersion);
    }

    const runMigration = this.db.transaction(() => {
      // Tabelas base (v1 + v2)
      this.db.exec(`
        CREATE TABLE IF NOT EXISTS neurons (
          id TEXT PRIMARY KEY,
          label TEXT NOT NULL,
          kind TEXT NOT NULL,
          layer INTEGER NOT NULL DEFAULT 0,
          bias REAL NOT NULL,
          z REAL NOT NULL DEFAULT 0,
          activation REAL NOT NULL,
          activation_fn TEXT NOT NULL DEFAULT 'sigmoid',
          gradient REAL NOT NULL DEFAULT 0,
          importance REAL NOT NULL DEFAULT 0.5,
          activation_history TEXT NOT NULL DEFAULT '[]',
          learning_history TEXT NOT NULL DEFAULT '[]',
          created_at TEXT NOT NULL,
          last_active TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS synapses (
          id TEXT PRIMARY KEY,
          source_id TEXT NOT NULL,
          target_id TEXT NOT NULL,
          weight REAL NOT NULL,
          gradient REAL NOT NULL DEFAULT 0,
          uses INTEGER NOT NULL,
          change_history TEXT NOT NULL DEFAULT '[]',
          knowledge_evidence TEXT NOT NULL DEFAULT '[]',
          created_at TEXT NOT NULL DEFAULT '',
          updated_at TEXT NOT NULL,
          UNIQUE(source_id, target_id)
        );

        CREATE TABLE IF NOT EXISTS experiences (
          id TEXT PRIMARY KEY,
          input TEXT NOT NULL,
          concepts TEXT NOT NULL,
          created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS loss_history (
          id INTEGER PRIMARY KEY AUTOINCREMENT,
          timestamp TEXT NOT NULL,
          loss REAL NOT NULL,
          source TEXT NOT NULL,
          epoch INTEGER
        );

        CREATE TABLE IF NOT EXISTS evaluations (
          id TEXT PRIMARY KEY,
          task_type TEXT NOT NULL,
          cue_concepts TEXT NOT NULL,
          expected_concept TEXT NOT NULL,
          predicted_concepts TEXT NOT NULL,
          category TEXT NOT NULL,
          confidence REAL NOT NULL,
          timestamp TEXT NOT NULL,
          evaluation_source TEXT NOT NULL DEFAULT 'in_sample'
        );

        CREATE TABLE IF NOT EXISTS training_examples (
          id TEXT PRIMARY KEY,
          name TEXT NOT NULL,
          inputs TEXT NOT NULL,
          targets TEXT NOT NULL,
          created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS app_state (
          key TEXT PRIMARY KEY,
          value TEXT NOT NULL,
          updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS network_config (
          key TEXT PRIMARY KEY,
          value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS conversations (
          id TEXT PRIMARY KEY,
          title TEXT NOT NULL,
          summary TEXT NOT NULL DEFAULT '',
          created_at TEXT NOT NULL,
          updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS chat_messages (
          id TEXT PRIMARY KEY,
          conversation_id TEXT NOT NULL,
          role TEXT NOT NULL,
          content TEXT NOT NULL,
          concepts TEXT NOT NULL DEFAULT '[]',
          timestamp TEXT NOT NULL,
          message_index INTEGER NOT NULL,
          request_id TEXT,
          FOREIGN KEY(conversation_id) REFERENCES conversations(id)
        );

        CREATE INDEX IF NOT EXISTS idx_chat_messages_conv_idx
          ON chat_messages(conversation_id, message_index);
        CREATE INDEX IF NOT EXISTS idx_chat_messages_ts
          ON chat_messages(timestamp DESC);
        CREATE UNIQUE INDEX IF NOT EXISTS idx_chat_messages_req
          ON chat_messages(conversation_id, role, request_id)
          WHERE request_id IS NOT NULL;
      `);

      // Migração incremental de colunas se veio da v1
      if (currentVersion === 1) {
        const neuronCols = this.getColumnNames("neurons");
        const neuronAlterations: Array<[string, string]> = [
          ["layer", "INTEGER NOT NULL DEFAULT 0"],
          ["z", "REAL NOT NULL DEFAULT 0"],
          ["activation_fn", "TEXT NOT NULL DEFAULT 'sigmoid'"],
          ["gradient", "REAL NOT NULL DEFAULT 0"],
          ["importance", "REAL NOT NULL DEFAULT 0.5"],
          ["activation_history", "TEXT NOT NULL DEFAULT '[]'"],
          ["learning_history", "TEXT NOT NULL DEFAULT '[]'"],
        ];
        for (const [col, def] of neuronAlterations) {
          if (!neuronCols.has(col)) {
            this.db.exec(`ALTER TABLE neurons ADD COLUMN ${col} ${def}`);
          }
        }

        const synapseCols = this.getColumnNames("synapses");
        const synapseAlterations: Array<[string, string]> = [
          ["gradient", "REAL NOT NULL DEFAULT 0"],
          ["change_history", "TEXT NOT NULL DEFAULT '[]'"],
          ["created_at", "TEXT NOT NULL DEFAULT ''"],
        ];
        for (const [col, def] of synapseAlterations) {
          if (!synapseCols.has(col)) {
            this.db.exec(`ALTER TABLE synapses ADD COLUMN ${col} ${def}`);
          }
        }
      }

      const currentSynapseColumns = this.getColumnNames("synapses");
      if (!currentSynapseColumns.has("knowledge_evidence")) {
        this.db.exec("ALTER TABLE synapses ADD COLUMN knowledge_evidence TEXT NOT NULL DEFAULT '[]'");
      }

      const currentEvaluationColumns = this.getColumnNames("evaluations");
      if (!currentEvaluationColumns.has("evaluation_source")) {
        this.db.exec("ALTER TABLE evaluations ADD COLUMN evaluation_source TEXT NOT NULL DEFAULT 'in_sample'");
      }

      this.db
        .prepare(
          "INSERT INTO schema_meta (key, value) VALUES ('version', ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value"
        )
        .run(String(CURRENT_SCHEMA_VERSION));
    });

    runMigration();
  }

  getSchemaVersion(): number {
    const row = this.db
      .prepare("SELECT value FROM schema_meta WHERE key = 'version'")
      .get() as { value: string } | undefined;
    return row ? Number(row.value) : 0;
  }

  loadState(): BrainState {
    const neuronRows = this.db
      .prepare("SELECT * FROM neurons")
      .all() as Array<Record<string, unknown>>;
    const neurons: Neuron[] = neuronRows.map((r) => ({
      id: String(r.id),
      label: String(r.label),
      kind: String(r.kind) as Neuron["kind"],
      layer: Number(r.layer ?? 0),
      bias: Number(r.bias ?? 0),
      z: Number(r.z ?? 0),
      activation: Number(r.activation ?? 0),
      activationFn: (r.activation_fn
        ? String(r.activation_fn)
        : "sigmoid") as Neuron["activationFn"],
      gradient: Number(r.gradient ?? 0),
      importance: Number(r.importance ?? 0.5),
      activationHistory: safeJsonParse(r.activation_history, []),
      learningHistory: safeJsonParse(r.learning_history, []),
      created_at: String(r.created_at),
      last_active: String(r.last_active),
    }));

    const synapseRows = this.db
      .prepare("SELECT * FROM synapses")
      .all() as Array<Record<string, unknown>>;
    const synapses: Synapse[] = synapseRows.map((r) => ({
      id: String(r.id),
      source_id: String(r.source_id),
      target_id: String(r.target_id),
      weight: Number(r.weight ?? 0),
      gradient: Number(r.gradient ?? 0),
      uses: Number(r.uses ?? 0),
      changeHistory: safeJsonParse(r.change_history, []),
      knowledgeEvidence: safeJsonParse(r.knowledge_evidence, []),
      created_at: String(r.created_at || r.updated_at),
      updated_at: String(r.updated_at),
    }));

    const expRows = this.db
      .prepare("SELECT * FROM experiences ORDER BY created_at DESC LIMIT 500")
      .all() as Array<Record<string, unknown>>;
    const experiences: Experience[] = expRows.map((r) => ({
      id: String(r.id),
      input: String(r.input),
      concepts: safeJsonParse(r.concepts, []),
      created_at: String(r.created_at),
    }));

    // Experiências citadas por knowledgeEvidence permanecem carregadas mesmo
    // quando saem da janela recente, preservando a verificação de proveniência.
    const loadedExperienceIds = new Set(experiences.map((experience) => experience.id));
    const referencedExperienceIds = [...new Set(
      synapses.flatMap((synapse) =>
        (synapse.knowledgeEvidence ?? [])
          .map((entry) => entry.sourceExperienceId)
          .filter((id): id is string => Boolean(id))
      )
    )].filter((id) => !loadedExperienceIds.has(id)).slice(0, 1_000);
    if (referencedExperienceIds.length > 0) {
      const placeholders = referencedExperienceIds.map(() => "?").join(",");
      const referencedRows = this.db
        .prepare(`SELECT * FROM experiences WHERE id IN (${placeholders})`)
        .all(...referencedExperienceIds) as Array<Record<string, unknown>>;
      for (const row of referencedRows) {
        experiences.push({
          id: String(row.id),
          input: String(row.input),
          concepts: safeJsonParse(row.concepts, []),
          created_at: String(row.created_at),
        });
      }
    }

    const lossRows = this.db
      .prepare(
        "SELECT timestamp, loss, source, epoch FROM loss_history ORDER BY id DESC LIMIT 300"
      )
      .all() as Array<Record<string, unknown>>;
    const lossHistory: LossHistoryEntry[] = lossRows.map((r) => ({
      timestamp: String(r.timestamp),
      loss: Number(r.loss),
      source: String(r.source),
      epoch: r.epoch !== null && r.epoch !== undefined ? Number(r.epoch) : undefined,
    }));

    const evalRows = this.db
      .prepare("SELECT * FROM evaluations ORDER BY timestamp DESC LIMIT 200")
      .all() as Array<Record<string, unknown>>;
    const evaluations: EvaluationRecord[] = evalRows.map((r) => ({
      id: String(r.id),
      taskType: String(r.task_type) as EvaluationRecord["taskType"],
      cueConcepts: safeJsonParse(r.cue_concepts, []),
      expectedConcept: String(r.expected_concept),
      predictedConcepts: safeJsonParse(r.predicted_concepts, []),
      category: String(r.category) as EvaluationRecord["category"],
      confidence: Number(r.confidence),
      timestamp: String(r.timestamp),
      evaluationSource: String(r.evaluation_source ?? "in_sample") as EvaluationRecord["evaluationSource"],
    }));

    const exampleRows = this.db
      .prepare("SELECT * FROM training_examples ORDER BY created_at DESC LIMIT 200")
      .all() as Array<Record<string, unknown>>;
    const trainingExamples: StoredTrainingExample[] = exampleRows.map((r) => ({
      id: String(r.id),
      name: String(r.name),
      inputs: safeJsonParse(r.inputs, []),
      targets: safeJsonParse(r.targets, []),
      created_at: String(r.created_at),
    }));

    const cfgRow = this.db
      .prepare("SELECT value FROM network_config WHERE key = 'config'")
      .get() as { value: string } | undefined;
    const config: NetworkConfig = cfgRow
      ? { ...DEFAULT_NETWORK_CONFIG, ...safeJsonParse(cfgRow.value, {}) }
      : { ...DEFAULT_NETWORK_CONFIG };

    return {
      neurons,
      synapses,
      experiences,
      lossHistory,
      evaluations,
      trainingExamples,
      config,
    };
  }

  /**
   * Persiste todo o estado relevante em uma única transação atômica.
   */
  saveState(state: BrainState, options: { pruneWeakThreshold?: number } = {}): void {
    // Pruning is applied to the shared state object first, so RAM and SQLite
    // receive the same synapse set instead of diverging after persistence.
    if (options.pruneWeakThreshold !== undefined) {
      const threshold = Number.isFinite(options.pruneWeakThreshold)
        ? Math.max(0, options.pruneWeakThreshold)
        : 0;
      state.synapses = state.synapses.filter((synapse) => Math.abs(synapse.weight) >= threshold);
    }

    const upsertNeuron = this.db.prepare(`
      INSERT INTO neurons (
        id, label, kind, layer, bias, z, activation, activation_fn,
        gradient, importance, activation_history, learning_history, created_at, last_active
      ) VALUES (
        @id, @label, @kind, @layer, @bias, @z, @activation, @activationFn,
        @gradient, @importance, @activationHistory, @learningHistory, @created_at, @last_active
      )
      ON CONFLICT(id) DO UPDATE SET
        label=excluded.label,
        kind=excluded.kind,
        layer=excluded.layer,
        bias=excluded.bias,
        z=excluded.z,
        activation=excluded.activation,
        activation_fn=excluded.activation_fn,
        gradient=excluded.gradient,
        importance=excluded.importance,
        activation_history=excluded.activation_history,
        learning_history=excluded.learning_history,
        last_active=excluded.last_active
    `);

    const upsertSynapse = this.db.prepare(`
      INSERT INTO synapses (
        id, source_id, target_id, weight, gradient, uses, change_history, knowledge_evidence, created_at, updated_at
      ) VALUES (
        @id, @source_id, @target_id, @weight, @gradient, @uses, @changeHistory, @knowledgeEvidence, @created_at, @updated_at
      )
      ON CONFLICT(source_id, target_id) DO UPDATE SET
        id=excluded.id,
        weight=excluded.weight,
        gradient=excluded.gradient,
        uses=excluded.uses,
        change_history=excluded.change_history,
        knowledge_evidence=excluded.knowledge_evidence,
        updated_at=excluded.updated_at
    `);

    const insertExperience = this.db.prepare(`
      INSERT OR IGNORE INTO experiences (id, input, concepts, created_at)
      VALUES (@id, @input, @concepts, @created_at)
    `);

    const insertEval = this.db.prepare(`
      INSERT OR IGNORE INTO evaluations (
        id, task_type, cue_concepts, expected_concept, predicted_concepts, category, confidence, timestamp, evaluation_source
      ) VALUES (
        @id, @taskType, @cueConcepts, @expectedConcept, @predictedConcepts, @category, @confidence, @timestamp, @evaluationSource
      )
    `);

    const insertExample = this.db.prepare(`
      INSERT OR IGNORE INTO training_examples (id, name, inputs, targets, created_at)
      VALUES (@id, @name, @inputs, @targets, @created_at)
    `);

    const upsertConfig = this.db.prepare(`
      INSERT INTO network_config (key, value) VALUES ('config', ?)
      ON CONFLICT(key) DO UPDATE SET value=excluded.value
    `);

    const protectedExperienceIds = [...new Set(
      state.synapses.flatMap((synapse) =>
        (synapse.knowledgeEvidence ?? [])
          .map((entry) => entry.sourceExperienceId)
          .filter((id): id is string => Boolean(id))
      )
    )];

    const tx = this.db.transaction(() => {
      for (const n of state.neurons) {
        upsertNeuron.run({
          ...n,
          activationHistory: JSON.stringify(n.activationHistory),
          learningHistory: JSON.stringify(n.learningHistory),
        });
      }

      for (const s of state.synapses) {
        upsertSynapse.run({
          ...s,
          changeHistory: JSON.stringify(s.changeHistory),
          knowledgeEvidence: JSON.stringify(s.knowledgeEvidence ?? []),
        });
      }

      // The neuron/synapse tables are the live network snapshot. Remove rows
      // that no longer exist in memory, including synapses pruned above.
      const deleteRowsMissingFromState = (
        table: "neurons" | "synapses" | "experiences" | "evaluations" | "training_examples",
        ids: string[]
      ) => {
        // A temporary snapshot table avoids SQLite's bind-parameter ceiling when
        // the network approaches its 4,000-synapse capacity.
        const snapshotTable = `snapshot_${table}`;
        this.db.exec(`CREATE TEMP TABLE IF NOT EXISTS ${snapshotTable} (id TEXT PRIMARY KEY)`);
        this.db.exec(`DELETE FROM ${snapshotTable}`);
        const insertSnapshotId = this.db.prepare(`INSERT OR IGNORE INTO ${snapshotTable} (id) VALUES (?)`);
        for (const id of ids) insertSnapshotId.run(id);
        this.db.exec(`DELETE FROM ${table} WHERE NOT EXISTS (
          SELECT 1 FROM ${snapshotTable} WHERE ${snapshotTable}.id = ${table}.id
        )`);
      };
      deleteRowsMissingFromState("synapses", state.synapses.map((synapse) => synapse.id));
      deleteRowsMissingFromState("neurons", state.neurons.map((neuron) => neuron.id));

      for (const e of state.experiences.slice(0, 500)) {
        insertExperience.run({
          ...e,
          concepts: JSON.stringify(e.concepts),
        });
      }

      for (const ev of state.evaluations.slice(0, 200)) {
        insertEval.run({
          ...ev,
          cueConcepts: JSON.stringify(ev.cueConcepts),
          predictedConcepts: JSON.stringify(ev.predictedConcepts),
          evaluationSource: ev.evaluationSource ?? "in_sample",
        });
      }

      for (const ex of state.trainingExamples.slice(0, 200)) {
        insertExample.run({
          ...ex,
          inputs: JSON.stringify(ex.inputs),
          targets: JSON.stringify(ex.targets),
        });
      }

      deleteRowsMissingFromState("experiences", [
        ...state.experiences.slice(0, 500).map((item) => item.id),
        ...protectedExperienceIds,
      ]);
      deleteRowsMissingFromState("evaluations", state.evaluations.slice(0, 200).map((item) => item.id));
      deleteRowsMissingFromState("training_examples", state.trainingExamples.slice(0, 200).map((item) => item.id));

      // loss_history is also a bounded snapshot: deleting first prevents stale
      // rows and duplicate tails when an in-memory history is pruned or reset.
      this.db.exec("DELETE FROM loss_history");
      const insertLoss = this.db.prepare(
        "INSERT INTO loss_history (timestamp, loss, source, epoch) VALUES (?, ?, ?, ?)"
      );
      for (const item of [...state.lossHistory].slice(0, 300).reverse()) {
        insertLoss.run(item.timestamp, item.loss, item.source, item.epoch ?? null);
      }

      upsertConfig.run(JSON.stringify(state.config));

    });

    tx();
  }

  getAppState<T>(key: string): T | null {
    const row = this.db.prepare("SELECT value FROM app_state WHERE key = ?").get(key) as
      | { value: string }
      | undefined;
    if (!row) return null;
    return safeJsonParse<T | null>(row.value, null);
  }

  setAppState(key: string, value: unknown): void {
    this.db.prepare("INSERT INTO app_state (key, value, updated_at) VALUES (?, ?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at")
      .run(key, JSON.stringify(value), new Date().toISOString());
  }

  close(): void {
    this.db.close();
  }

  createConversation(title = "Nova conversa", id?: string): ConversationRecord {
    const now = new Date().toISOString();
    const conv: ConversationRecord = {
      id: id ?? crypto.randomUUID(),
      title: title.trim().slice(0, 120) || "Nova conversa",
      summary: "",
      created_at: now,
      updated_at: now,
    };
    this.db
      .prepare(
        `INSERT INTO conversations (id, title, summary, created_at, updated_at)
         VALUES (@id, @title, @summary, @created_at, @updated_at)
         ON CONFLICT(id) DO NOTHING`
      )
      .run(conv);
    return conv;
  }

  getConversation(id: string): ConversationRecord | null {
    const row = this.db
      .prepare("SELECT * FROM conversations WHERE id = ?")
      .get(id) as ConversationRecord | undefined;
    return row ?? null;
  }

  listConversations(limit = 30): ConversationRecord[] {
    return this.db
      .prepare("SELECT * FROM conversations ORDER BY updated_at DESC LIMIT ?")
      .all(limit) as ConversationRecord[];
  }

  updateConversationTitle(id: string, title: string): void {
    this.db
      .prepare("UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?")
      .run(title.trim().slice(0, 120), new Date().toISOString(), id);
  }

  updateConversationSummary(id: string, summary: string): void {
    this.db
      .prepare("UPDATE conversations SET summary = ?, updated_at = ? WHERE id = ?")
      .run(summary, new Date().toISOString(), id);
  }

  appendMessage(params: {
    conversationId: string;
    role: "user" | "assistant";
    content: string;
    concepts?: string[];
    requestId?: string | null;
  }): ChatMessageRecord {
    if (!this.getConversation(params.conversationId)) {
      throw new Error("A conversa informada não existe.");
    }
    const tx = this.db.transaction(() => {
      if (params.requestId) {
        const dup = this.db
          .prepare(
            "SELECT * FROM chat_messages WHERE conversation_id = ? AND role = ? AND request_id = ?"
          )
          .get(params.conversationId, params.role, params.requestId) as
          | (Omit<ChatMessageRecord, "concepts"> & { concepts: string })
          | undefined;
        if (dup) {
          if (params.role === "user" && params.concepts?.length) {
            this.db.prepare("UPDATE chat_messages SET concepts = ? WHERE id = ?")
              .run(JSON.stringify(params.concepts), dup.id);
            dup.concepts = JSON.stringify(params.concepts);
          }
          return {
            ...dup,
            concepts: safeJsonParse(dup.concepts, [] as string[]),
          };
        }
      }

      if (params.role === "user" && params.requestId) {
        const existingUser = this.db.prepare(
          "SELECT * FROM chat_messages WHERE conversation_id = ? AND role = 'user' AND content = ? AND request_id IS NULL ORDER BY message_index DESC LIMIT 1"
        ).get(params.conversationId, params.content) as
          | (Omit<ChatMessageRecord, "concepts"> & { concepts: string })
          | undefined;
        if (existingUser) {
          const update = this.db.prepare("UPDATE chat_messages SET request_id = ?, concepts = ? WHERE id = ? AND request_id IS NULL");
          update.run(params.requestId, JSON.stringify(params.concepts ?? []), existingUser.id);
          return { ...existingUser, request_id: params.requestId, concepts: params.concepts ?? [] };
        }
      }

      const maxRow = this.db
        .prepare(
          "SELECT COALESCE(MAX(message_index), -1) as max_idx FROM chat_messages WHERE conversation_id = ?"
        )
        .get(params.conversationId) as { max_idx: number };

      const now = new Date().toISOString();
      const msg: ChatMessageRecord = {
        id: crypto.randomUUID(),
        conversation_id: params.conversationId,
        role: params.role,
        content: params.content,
        concepts: params.concepts ?? [],
        timestamp: now,
        message_index: maxRow.max_idx + 1,
        request_id: params.requestId ?? null,
      };

      this.db
        .prepare(
          `INSERT INTO chat_messages (
            id, conversation_id, role, content, concepts, timestamp, message_index, request_id
          ) VALUES (
            @id, @conversation_id, @role, @content, @concepts, @timestamp, @message_index, @request_id
          )`
        )
        .run({
          ...msg,
          concepts: JSON.stringify(msg.concepts),
        });

      this.db
        .prepare("UPDATE conversations SET updated_at = ? WHERE id = ?")
        .run(now, params.conversationId);

      return msg;
    });

    return tx();
  }

  getConversationMessages(
    conversationId: string,
    limit = 200
  ): ChatMessageRecord[] {
    const rows = this.db
      .prepare(
        `SELECT * FROM (
          SELECT * FROM chat_messages
          WHERE conversation_id = ?
          ORDER BY message_index DESC
          LIMIT ?
        ) ORDER BY message_index ASC`
      )
      .all(conversationId, limit) as Array<
      Omit<ChatMessageRecord, "concepts"> & { concepts: string }
    >;

    return rows.map((r) => ({
      ...r,
      concepts: safeJsonParse(r.concepts, [] as string[]),
    }));
  }

  getRecentMessagesAcrossConversations(
    excludeConversationId: string,
    limit = 250
  ): Array<ChatMessageRecord & { conversation_title: string }> {
    const rows = this.db
      .prepare(
        `SELECT m.*, c.title as conversation_title
         FROM chat_messages m
         JOIN conversations c ON c.id = m.conversation_id
         WHERE m.conversation_id != ?
         ORDER BY m.timestamp DESC
         LIMIT ?`
      )
      .all(excludeConversationId, limit) as Array<
      Omit<ChatMessageRecord, "concepts"> & {
        concepts: string;
        conversation_title: string;
      }
    >;

    return rows.map((r) => ({
      ...r,
      concepts: safeJsonParse(r.concepts, [] as string[]),
    }));
  }
}

function safeJsonParse<T>(raw: unknown, fallback: T): T {
  if (typeof raw !== "string") return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

let defaultStore: BrainStore | null = null;

export function getDefaultStore(): BrainStore {
  if (!defaultStore) {
    defaultStore = new BrainStore(
      process.env.NEURAL_BRAIN_DB || "neural-brain.sqlite"
    );
  }
  return defaultStore;
}
