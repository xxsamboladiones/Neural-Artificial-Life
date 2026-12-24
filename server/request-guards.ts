import type { RequestHandler } from "express";

interface RateLimitOptions {
  windowMs: number;
  max: number;
  message?: string;
}

/** Limite simples em memória por IP, adequado ao processo local do Neural Brain. */
export function createRateLimiter(options: RateLimitOptions): RequestHandler {
  const buckets = new Map<string, { count: number; resetAt: number }>();
  const windowMs = Math.max(1_000, Math.floor(options.windowMs));
  const max = Math.max(1, Math.floor(options.max));

  return (req, res, next) => {
    const now = Date.now();
    const key = req.ip || req.socket.remoteAddress || "unknown";
    let bucket = buckets.get(key);

    if (!bucket || bucket.resetAt <= now) {
      bucket = { count: 0, resetAt: now + windowMs };
      buckets.set(key, bucket);
    }

    // Bound stale bookkeeping if many local clients connect over time.
    if (buckets.size > 2_000) {
      for (const [entryKey, entry] of buckets) {
        if (entry.resetAt <= now) buckets.delete(entryKey);
      }
    }

    res.setHeader("RateLimit-Limit", String(max));
    res.setHeader("RateLimit-Remaining", String(Math.max(0, max - bucket.count)));
    res.setHeader("RateLimit-Reset", String(Math.ceil(bucket.resetAt / 1000)));

    if (bucket.count >= max) {
      return res.status(429).json({
        error: options.message ?? "Limite de requisições atingido. Tente novamente em instantes.",
      });
    }

    bucket.count += 1;
    return next();
  };
}

/** Limita trabalhos CPU-bound simultâneos entre endpoints caros. */
export function createConcurrencyLimiter(maxConcurrent: number): RequestHandler {
  const max = Math.max(1, Math.floor(maxConcurrent));
  let active = 0;

  return (_req, res, next) => {
    if (active >= max) {
      return res.status(503).json({
        error: "O Neural Brain já está executando o número máximo de operações pesadas.",
      });
    }

    active += 1;
    let released = false;
    const release = () => {
      if (released) return;
      released = true;
      active = Math.max(0, active - 1);
    };

    res.once("finish", release);
    res.once("close", release);
    return next();
  };
}
