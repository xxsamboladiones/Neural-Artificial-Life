import type { PlatformActor, RememberInput, PlatformMemoryService } from "./platform-memory-service.js";
export function remember(service: PlatformMemoryService, actor: PlatformActor, input: RememberInput) {
  return service.remember(actor, input);
}
export type { PlatformActor, RememberInput };
