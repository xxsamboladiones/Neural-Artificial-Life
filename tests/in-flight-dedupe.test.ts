import assert from "node:assert/strict";
import test from "node:test";
import { runDeduplicated } from "../server/in-flight.js";

test("concurrent requests receive the same data promise and execute once", async () => {
  const registry = new Map<string, Promise<{ reply: string }>>();
  let executions = 0;
  let resolveOperation!: (value: { reply: string }) => void;

  const operation = () => new Promise<{ reply: string }>((resolve) => {
    executions++;
    resolveOperation = resolve;
  });

  const first = runDeduplicated(registry, "conversation:request-1", operation);
  const second = runDeduplicated(registry, "conversation:request-1", operation);

  assert.equal(first, second);
  await Promise.resolve();
  assert.equal(executions, 1);

  resolveOperation({ reply: "resposta única" });
  const [firstResult, secondResult] = await Promise.all([first, second]);

  assert.deepEqual(firstResult, { reply: "resposta única" });
  assert.equal(firstResult, secondResult);
  await Promise.resolve();
  assert.equal(registry.size, 0);
});

test("failed operations are removed so a later request can retry", async () => {
  const registry = new Map<string, Promise<string>>();
  const failure = runDeduplicated(registry, "retry-key", async () => {
    throw new Error("falha simulada");
  });

  await assert.rejects(failure, /falha simulada/);
  await Promise.resolve();
  assert.equal(registry.has("retry-key"), false);

  const retry = runDeduplicated(registry, "retry-key", async () => "ok");
  assert.equal(await retry, "ok");
});
