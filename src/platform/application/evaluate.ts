import type { PlatformActor, ReviewInput, PlatformMemoryService } from "./platform-memory-service.js";
import type { MemoryId } from "../domain/ids.js";
export function evaluate(service: PlatformMemoryService, actor: PlatformActor, memoryId: MemoryId, input: ReviewInput) {
  return service.evaluate(actor, memoryId, input);
}
export type { ReviewInput };
