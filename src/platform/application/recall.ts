import type { PlatformActor, RecallInput, PlatformMemoryService } from "./platform-memory-service.js";
export function recall(service: PlatformMemoryService, actor: PlatformActor, input: RecallInput = {}) {
  return service.recall(actor, input);
}
export type { RecallInput };
