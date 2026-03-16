/**
 * OllamaAdapter - Ollama implementation of the generic provider adapter contract.
 *
 * This service owns Ollama HTTP API semantics and emits provider events.
 * It does not perform cross-provider routing, shared event fan-out, or
 * checkpoint orchestration.
 *
 * Uses Effect `ServiceMap.Service` for dependency injection and returns the
 * shared provider-adapter error channel with `provider: "ollama"` context.
 *
 * Mirrors: apps/server/src/provider/Services/CodexAdapter.ts
 *
 * @module OllamaAdapter
 */
import { ServiceMap } from "effect";

import type { ProviderAdapterError } from "../Errors.ts";
import type { ProviderAdapterShape } from "./ProviderAdapter.ts";

/**
 * OllamaAdapterShape - Service API for the Ollama provider adapter.
 */
export interface OllamaAdapterShape extends ProviderAdapterShape<ProviderAdapterError> {
  readonly provider: "ollama";
}

/**
 * OllamaAdapter - Service tag for Ollama provider adapter operations.
 */
export class OllamaAdapter extends ServiceMap.Service<OllamaAdapter, OllamaAdapterShape>()(
  "t3/provider/Services/OllamaAdapter",
) {}
