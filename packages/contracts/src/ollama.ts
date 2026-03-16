/**
 * Ollama provider contract definitions.
 *
 * All Ollama-specific schemas, model catalogue data, and configuration live
 * here so that consuming modules (model.ts, orchestration.ts, provider.ts)
 * can `import * as Ollama from "./ollama"` and slot values into the existing
 * Record<ProviderKind, ...> structures with minimal diff against upstream.
 *
 * This is a precursor to a proper adapter/registration pattern — upstream
 * t3code currently hard-codes everything around the single "codex" provider
 * and hasn't signalled what a multi-provider registry would look like. By
 * isolating our additions in one file we keep the footprint small and easy
 * to refactor once (if) an official pattern emerges.
 */
import { Schema } from "effect";
import { TrimmedNonEmptyString } from "./baseSchemas";
import type { CodexReasoningEffort } from "./model";

export const PROVIDER_KIND = "ollama" as const;

export const ModelOptions = Schema.Struct({});
export type ModelOptions = typeof ModelOptions.Type;

export const ProviderStartOptions = Schema.Struct({
  baseUrl: Schema.optional(TrimmedNonEmptyString),
});

export const MODEL_OPTIONS = [
  { slug: "llama3:8b", name: "Llama 3 8B" },
] as const;

export const DEFAULT_MODEL = "llama3:8b";

export const MODEL_SLUG_ALIASES: Record<string, string> = {};

export const REASONING_EFFORT_OPTIONS: readonly CodexReasoningEffort[] = [];

export const DEFAULT_REASONING_EFFORT: CodexReasoningEffort | null = null;
