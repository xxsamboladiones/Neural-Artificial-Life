import { EventEmitter } from "node:events";
import { describe, it } from "node:test";
import assert from "node:assert/strict";
import type { Request, Response } from "express";
import { createConcurrencyLimiter, createRateLimiter } from "../server/request-guards.js";

function mockRequest(ip: string): Request {
  return {
    ip,
    socket: { remoteAddress: ip },
  } as unknown as Request;
}

function mockResponse(): Response & EventEmitter & {
  statusCode?: number;
  body?: unknown;
  headers: Map<string, string>;
} {
  const response = new EventEmitter() as EventEmitter & {
    statusCode?: number;
    body?: unknown;
    headers: Map<string, string>;
    setHeader(name: string, value: string): void;
    status(code: number): typeof response;
    json(value: unknown): typeof response;
  };
  response.headers = new Map();
  response.setHeader = (name, value) => response.headers.set(name, value);
  response.status = (code) => {
    response.statusCode = code;
    return response;
  };
  response.json = (value) => {
    response.body = value;
    return response;
  };
  return response as unknown as Response & EventEmitter & {
    statusCode?: number;
    body?: unknown;
    headers: Map<string, string>;
  };
}

describe("Proteções de requisição da API", () => {
  it("limita frequência por IP e mantém buckets independentes", () => {
    const limiter = createRateLimiter({ windowMs: 60_000, max: 1 });
    let nextCalls = 0;
    const next = () => { nextCalls += 1; };

    const first = mockResponse();
    limiter(mockRequest("127.0.0.1"), first, next);
    assert.equal(nextCalls, 1);
    assert.equal(first.headers.get("RateLimit-Limit"), "1");

    const second = mockResponse();
    limiter(mockRequest("127.0.0.1"), second, next);
    assert.equal(second.statusCode, 429);
    assert.deepEqual(second.body, {
      error: "Limite de requisições atingido. Tente novamente em instantes.",
    });
    assert.equal(nextCalls, 1);

    limiter(mockRequest("127.0.0.2"), mockResponse(), next);
    assert.equal(nextCalls, 2);
  });

  it("limita concorrência e libera slots uma única vez ao fechar ou concluir", () => {
    const limiter = createConcurrencyLimiter(1);
    let nextCalls = 0;
    const next = () => { nextCalls += 1; };

    const first = mockResponse();
    limiter(mockRequest("127.0.0.1"), first, next);
    assert.equal(nextCalls, 1);

    const blocked = mockResponse();
    limiter(mockRequest("127.0.0.2"), blocked, next);
    assert.equal(blocked.statusCode, 503);
    assert.equal(nextCalls, 1);

    first.emit("finish");
    first.emit("close");
    limiter(mockRequest("127.0.0.2"), mockResponse(), next);
    assert.equal(nextCalls, 2);
  });
});
