/**
 * OllamaAdapterLive - Live implementation for the Ollama provider adapter.
 *
 * Manages Ollama sessions via an in-memory session map and emits provider
 * runtime events through an unbounded queue. Supports streaming chat via
 * the Ollama `/api/chat` NDJSON endpoint.
 *
 * Mirrors: apps/server/src/provider/Layers/CodexAdapter.ts
 *
 * @module OllamaAdapterLive
 */
import {
  type ProviderRuntimeEvent,
  type ProviderSession,
  EventId,
  ThreadId,
  TurnId,
} from "@t3tools/contracts";
import { Effect, Layer, Queue, Stream } from "effect";

import { ServerConfig } from "../../config.ts";
import {
  ProviderAdapterRequestError,
  ProviderAdapterSessionNotFoundError,
  ProviderAdapterValidationError,
  type ProviderAdapterError,
} from "../Errors.ts";
import { OllamaAdapter, type OllamaAdapterShape } from "../Services/OllamaAdapter.ts";

const PROVIDER = "ollama" as const;

interface OllamaMessage {
  readonly role: "user" | "assistant" | "system";
  readonly content: string;
}

interface OllamaSessionState {
  readonly session: ProviderSession;
  readonly messages: OllamaMessage[];
  abortController: AbortController | null;
}

function makeEventId(): EventId {
  return EventId.makeUnsafe(crypto.randomUUID());
}

function makeTurnId(): TurnId {
  return TurnId.makeUnsafe(crypto.randomUUID());
}

function isoNow(): string {
  return new Date().toISOString();
}

const makeOllamaAdapter = () =>
  Effect.gen(function* () {
    const serverConfig = yield* Effect.service(ServerConfig);
    const services = yield* Effect.services<never>();
    const sessions = new Map<string, OllamaSessionState>();
    const runtimeEventQueue = yield* Queue.unbounded<ProviderRuntimeEvent>();

    yield* Effect.addFinalizer(() =>
      Effect.gen(function* () {
        for (const entry of sessions.values()) {
          entry.abortController?.abort();
        }
        sessions.clear();
        yield* Queue.shutdown(runtimeEventQueue);
      }),
    );

    const emitEvent = (event: ProviderRuntimeEvent) => Queue.offer(runtimeEventQueue, event);

    const startSession: OllamaAdapterShape["startSession"] = (input) =>
      Effect.gen(function* () {
        if (input.provider !== undefined && input.provider !== PROVIDER) {
          return yield* Effect.fail(
            new ProviderAdapterValidationError({
              provider: PROVIDER,
              operation: "startSession",
              issue: `Expected provider '${PROVIDER}' but received '${input.provider}'.`,
            }),
          );
        }

        const now = isoNow();
        const session: ProviderSession = {
          provider: PROVIDER,
          status: "running",
          runtimeMode: input.runtimeMode,
          threadId: input.threadId,
          createdAt: now,
          updatedAt: now,
          ...(input.cwd !== undefined ? { cwd: input.cwd } : {}),
          ...(input.model !== undefined ? { model: input.model } : {}),
        };

        sessions.set(input.threadId, { session, messages: [], abortController: null });

        yield* emitEvent({
          eventId: makeEventId(),
          provider: PROVIDER,
          threadId: input.threadId,
          createdAt: now,
          type: "session.started",
          payload: {},
        });

        yield* emitEvent({
          eventId: makeEventId(),
          provider: PROVIDER,
          threadId: input.threadId,
          createdAt: now,
          type: "session.state.changed",
          payload: { state: "ready" },
        });

        return session;
      });

    /**
     * Stream the Ollama /api/chat response in the background.
     * Emits content.delta events for each chunk, then turn.completed.
     * Runs as a detached async task so sendTurn returns immediately.
     */
    const streamOllamaChat = (
      baseUrl: string,
      model: string,
      entry: OllamaSessionState,
      threadId: ThreadId,
      turnId: TurnId,
    ) => {
      const abortController = new AbortController();
      entry.abortController = abortController;

      const emitQueued = (event: ProviderRuntimeEvent) =>
        Queue.offer(runtimeEventQueue, event).pipe(Effect.runPromiseWith(services));

      const run = async () => {
        try {
          const response = await fetch(`${baseUrl}/api/chat`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              model,
              messages: entry.messages,
              stream: true,
            }),
            signal: abortController.signal,
          });

          if (!response.ok) {
            const body = await response.text().catch(() => "");
            await emitQueued({
              eventId: makeEventId(),
              provider: PROVIDER,
              threadId,
              turnId,
              createdAt: isoNow(),
              type: "runtime.error",
              payload: {
                message: `Ollama HTTP ${response.status}: ${body}`,
                class: "provider_error" as const,
              },
            });
            await emitQueued({
              eventId: makeEventId(),
              provider: PROVIDER,
              threadId,
              turnId,
              createdAt: isoNow(),
              type: "turn.completed",
              payload: {
                state: "failed" as const,
                errorMessage: `Ollama HTTP ${response.status}`,
              },
            });
            entry.abortController = null;
            return;
          }

          const reader = response.body!.getReader();
          const decoder = new TextDecoder();
          let assistantContent = "";
          let buffer = "";

          while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split("\n");
            buffer = lines.pop() ?? "";

            for (const line of lines) {
              const trimmed = line.trim();
              if (!trimmed) continue;

              const chunk = JSON.parse(trimmed) as {
                message?: { content?: string };
                done?: boolean;
              };

              const delta = chunk.message?.content ?? "";
              if (delta) {
                assistantContent += delta;
                await emitQueued({
                  eventId: makeEventId(),
                  provider: PROVIDER,
                  threadId,
                  turnId,
                  createdAt: isoNow(),
                  type: "content.delta",
                  payload: {
                    streamKind: "assistant_text" as const,
                    delta,
                  },
                });
              }
            }
          }

          // Append assistant message to history.
          if (assistantContent) {
            entry.messages.push({ role: "assistant", content: assistantContent });
          }

          entry.abortController = null;

          await emitQueued({
            eventId: makeEventId(),
            provider: PROVIDER,
            threadId,
            turnId,
            createdAt: isoNow(),
            type: "turn.completed",
            payload: { state: "completed" as const },
          });

          await emitQueued({
            eventId: makeEventId(),
            provider: PROVIDER,
            threadId,
            turnId,
            createdAt: isoNow(),
            type: "session.state.changed",
            payload: { state: "ready" },
          });
        } catch (error) {
          entry.abortController = null;
          const message =
            error instanceof Error ? error.message : "Unknown streaming error";

          // Aborted requests are expected during interruptTurn.
          if (error instanceof DOMException && error.name === "AbortError") {
            await emitQueued({
              eventId: makeEventId(),
              provider: PROVIDER,
              threadId,
              turnId,
              createdAt: isoNow(),
              type: "turn.completed",
              payload: { state: "interrupted" as const },
            });
            await emitQueued({
              eventId: makeEventId(),
              provider: PROVIDER,
              threadId,
              turnId,
              createdAt: isoNow(),
              type: "session.state.changed",
              payload: { state: "ready" },
            });
            return;
          }

          await emitQueued({
            eventId: makeEventId(),
            provider: PROVIDER,
            threadId,
            turnId,
            createdAt: isoNow(),
            type: "runtime.error",
            payload: {
              message,
              class: "provider_error" as const,
            },
          });
          await emitQueued({
            eventId: makeEventId(),
            provider: PROVIDER,
            threadId,
            turnId,
            createdAt: isoNow(),
            type: "turn.completed",
            payload: {
              state: "failed" as const,
              errorMessage: message,
            },
          });
        }
      };

      // Fire and forget — errors are handled internally.
      run();
    };

    const sendTurn: OllamaAdapterShape["sendTurn"] = (input) =>
      Effect.gen(function* () {
        const entry = sessions.get(input.threadId);
        if (!entry) {
          return yield* Effect.fail(
            new ProviderAdapterSessionNotFoundError({
              provider: PROVIDER,
              threadId: input.threadId,
            }),
          );
        }

        const turnId = makeTurnId();
        const model = input.model ?? entry.session.model ?? "llama3:8b";

        // Append user message to history.
        if (input.input) {
          entry.messages.push({ role: "user", content: input.input });
        }

        // Emit turn.started.
        yield* emitEvent({
          eventId: makeEventId(),
          provider: PROVIDER,
          threadId: input.threadId,
          turnId,
          createdAt: isoNow(),
          type: "turn.started",
          payload: { model },
        });

        // Emit session.state.changed → running.
        yield* emitEvent({
          eventId: makeEventId(),
          provider: PROVIDER,
          threadId: input.threadId,
          turnId,
          createdAt: isoNow(),
          type: "session.state.changed",
          payload: { state: "running" },
        });

        // Launch streaming in the background.
        streamOllamaChat(
          serverConfig.ollamaBaseUrl,
          model,
          entry,
          input.threadId,
          turnId,
        );

        return { threadId: input.threadId, turnId };
      });

    const interruptTurn: OllamaAdapterShape["interruptTurn"] = (threadId) =>
      Effect.gen(function* () {
        const entry = sessions.get(threadId);
        if (!entry) {
          return yield* Effect.fail(
            new ProviderAdapterSessionNotFoundError({
              provider: PROVIDER,
              threadId,
            }),
          );
        }

        if (entry.abortController) {
          entry.abortController.abort();
          entry.abortController = null;
        }
      });

    const stopSession: OllamaAdapterShape["stopSession"] = (threadId) =>
      Effect.gen(function* () {
        const entry = sessions.get(threadId);
        if (!entry) {
          return yield* Effect.fail(
            new ProviderAdapterSessionNotFoundError({
              provider: PROVIDER,
              threadId,
            }),
          );
        }
        entry.abortController?.abort();
        sessions.delete(threadId);

        yield* emitEvent({
          eventId: makeEventId(),
          provider: PROVIDER,
          threadId,
          createdAt: isoNow(),
          type: "session.exited",
          payload: { exitKind: "graceful" },
        });
      });

    const listSessions: OllamaAdapterShape["listSessions"] = () =>
      Effect.sync(() => Array.from(sessions.values()).map((s) => s.session));

    const hasSession: OllamaAdapterShape["hasSession"] = (threadId) =>
      Effect.sync(() => sessions.has(threadId));

    const stopAll: OllamaAdapterShape["stopAll"] = () =>
      Effect.gen(function* () {
        const threadIds = Array.from(sessions.keys());
        for (const entry of sessions.values()) {
          entry.abortController?.abort();
        }
        sessions.clear();
        const now = isoNow();
        for (const threadId of threadIds) {
          yield* emitEvent({
            eventId: makeEventId(),
            provider: PROVIDER,
            threadId: ThreadId.makeUnsafe(threadId),
            createdAt: now,
            type: "session.exited",
            payload: { exitKind: "graceful" },
          });
        }
      });

    const notImplemented = (method: string) => (_threadId: ThreadId) =>
      Effect.fail(
        new ProviderAdapterRequestError({
          provider: PROVIDER,
          method,
          detail: `${method} is not yet implemented for the Ollama adapter.`,
        }),
      );

    const readThread: OllamaAdapterShape["readThread"] = (threadId) =>
      notImplemented("readThread")(threadId) as Effect.Effect<never, ProviderAdapterError>;

    const rollbackThread: OllamaAdapterShape["rollbackThread"] = (threadId, _numTurns) =>
      notImplemented("rollbackThread")(threadId) as Effect.Effect<never, ProviderAdapterError>;

    const respondToRequest: OllamaAdapterShape["respondToRequest"] = (
      threadId,
      _requestId,
      _decision,
    ) => notImplemented("respondToRequest")(threadId);

    const respondToUserInput: OllamaAdapterShape["respondToUserInput"] = (
      threadId,
      _requestId,
      _answers,
    ) => notImplemented("respondToUserInput")(threadId);

    return {
      provider: PROVIDER,
      capabilities: {
        sessionModelSwitch: "restart-session",
      },
      startSession,
      sendTurn,
      interruptTurn,
      readThread,
      rollbackThread,
      respondToRequest,
      respondToUserInput,
      stopSession,
      listSessions,
      hasSession,
      stopAll,
      streamEvents: Stream.fromQueue(runtimeEventQueue),
    } satisfies OllamaAdapterShape;
  });

export const OllamaAdapterLive = Layer.effect(OllamaAdapter, makeOllamaAdapter());
