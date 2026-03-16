/**
 * OllamaAdapterLive - Live implementation for the Ollama provider adapter.
 *
 * Manages Ollama sessions via an in-memory session map and emits provider
 * runtime events through an unbounded queue. This initial implementation
 * covers session lifecycle only — sendTurn and chat streaming come later.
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
} from "@t3tools/contracts";
import { Effect, Layer, Queue, Stream } from "effect";

import {
  ProviderAdapterRequestError,
  ProviderAdapterSessionNotFoundError,
  ProviderAdapterValidationError,
  type ProviderAdapterError,
} from "../Errors.ts";
import { OllamaAdapter, type OllamaAdapterShape } from "../Services/OllamaAdapter.ts";

const PROVIDER = "ollama" as const;

interface OllamaSessionState {
  readonly session: ProviderSession;
}

function makeEventId(): EventId {
  return EventId.makeUnsafe(crypto.randomUUID());
}

function isoNow(): string {
  return new Date().toISOString();
}

const makeOllamaAdapter = () =>
  Effect.gen(function* () {
    const sessions = new Map<string, OllamaSessionState>();
    const runtimeEventQueue = yield* Queue.unbounded<ProviderRuntimeEvent>();

    yield* Effect.addFinalizer(() =>
      Effect.gen(function* () {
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

        sessions.set(input.threadId, { session });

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

    const sendTurn: OllamaAdapterShape["sendTurn"] = (input) =>
      notImplemented("sendTurn")(input.threadId) as Effect.Effect<never, ProviderAdapterError>;

    const interruptTurn: OllamaAdapterShape["interruptTurn"] = (threadId, _turnId) =>
      notImplemented("interruptTurn")(threadId);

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
