/**
 * Compartilha o resultado de uma operação enquanto ela está em andamento.
 * A promessa contém somente dados da operação, nunca objetos de resposta HTTP.
 */
export function runDeduplicated<T>(
  registry: Map<string, Promise<T>>,
  key: string,
  operation: () => Promise<T>
): Promise<T> {
  const existing = registry.get(key);
  if (existing) return existing;

  const pending = Promise.resolve().then(operation);
  registry.set(key, pending);

  const clear = () => {
    if (registry.get(key) === pending) registry.delete(key);
  };
  void pending.then(clear, clear);

  return pending;
}
