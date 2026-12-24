import type { PlatformActor, RelateInput, PlatformMemoryService } from "./platform-memory-service.js";
export function relate(service: PlatformMemoryService, actor: PlatformActor, input: RelateInput) {
  return service.relate(actor, input);
}
export type { RelateInput };
