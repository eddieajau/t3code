/**
 * Mirrors: apps/server/src/provider/Layers/CodexAdapter.test.ts
 */
import assert from "node:assert/strict";
import { ThreadId } from "@t3tools/contracts";
import { it } from "@effect/vitest";
import { Effect, Fiber, Stream } from "effect";

import { Layer } from "effect";

import { ServerConfig, type ServerConfigShape } from "../../config.ts";
import { OllamaAdapter } from "../Services/OllamaAdapter.ts";
import { OllamaAdapterLive } from "./OllamaAdapter.ts";

const asThreadId = (value: string): ThreadId => ThreadId.makeUnsafe(value);

const testConfig: ServerConfigShape = {
  mode: "web",
  port: 0,
  host: undefined,
  cwd: "/tmp",
  keybindingsConfigPath: "/tmp/state/keybindings.json",
  stateDir: "/tmp/state",
  staticDir: undefined,
  devUrl: undefined,
  noBrowser: false,
  authToken: undefined,
  autoBootstrapProjectFromCwd: false,
  logWebSocketEvents: false,
  ollamaBaseUrl: "http://localhost:11434",
};

const testLayer = it.layer(
  OllamaAdapterLive.pipe(Layer.provide(Layer.succeed(ServerConfig, testConfig))),
);

testLayer("OllamaAdapterLive session lifecycle", (it) => {
  it.effect("startSession creates a session and emits session.started + session.state.changed", () =>
    Effect.gen(function* () {
      const adapter = yield* OllamaAdapter;
      const eventsFiber = yield* Stream.runCollect(Stream.take(adapter.streamEvents, 2)).pipe(
        Effect.forkChild,
      );

      const session = yield* adapter.startSession({
        threadId: asThreadId("thread-1"),
        provider: "ollama",
        runtimeMode: "full-access",
        model: "llama3:8b",
        cwd: "/tmp/workspace",
      });

      assert.equal(session.provider, "ollama");
      assert.equal(session.status, "running");
      assert.equal(session.threadId, "thread-1");
      assert.equal(session.runtimeMode, "full-access");
      assert.equal(session.model, "llama3:8b");
      assert.equal(session.cwd, "/tmp/workspace");

      const events = Array.from(yield* Fiber.join(eventsFiber));
      assert.equal(events.length, 2);
      assert.equal(events[0]?.type, "session.started");
      assert.equal(events[0]?.threadId, "thread-1");
      assert.equal(events[1]?.type, "session.state.changed");
      if (events[1]?.type === "session.state.changed") {
        assert.equal(events[1].payload.state, "ready");
      }
    }),
  );

  it.effect("startSession rejects wrong provider", () =>
    Effect.gen(function* () {
      const adapter = yield* OllamaAdapter;
      const result = yield* adapter
        .startSession({
          threadId: asThreadId("thread-bad"),
          provider: "codex",
          runtimeMode: "full-access",
        })
        .pipe(Effect.result);

      assert.equal(result._tag, "Failure");
      if (result._tag === "Failure") {
        assert.equal(result.failure._tag, "ProviderAdapterValidationError");
      }
    }),
  );

  it.effect("hasSession returns true for active sessions, false otherwise", () =>
    Effect.gen(function* () {
      const adapter = yield* OllamaAdapter;

      assert.equal(yield* adapter.hasSession(asThreadId("thread-2")), false);

      yield* adapter.startSession({
        threadId: asThreadId("thread-2"),
        runtimeMode: "full-access",
      });

      assert.equal(yield* adapter.hasSession(asThreadId("thread-2")), true);
      assert.equal(yield* adapter.hasSession(asThreadId("thread-unknown")), false);
    }),
  );

  it.effect("listSessions returns all active sessions", () =>
    Effect.gen(function* () {
      const adapter = yield* OllamaAdapter;

      yield* adapter.startSession({
        threadId: asThreadId("thread-3a"),
        runtimeMode: "full-access",
      });
      yield* adapter.startSession({
        threadId: asThreadId("thread-3b"),
        runtimeMode: "full-access",
      });

      const sessions = yield* adapter.listSessions();
      const threadIds = sessions.map((s) => s.threadId);
      assert.ok(threadIds.includes("thread-3a" as ThreadId));
      assert.ok(threadIds.includes("thread-3b" as ThreadId));
    }),
  );

  it.effect("stopSession removes the session and emits session.exited", () =>
    Effect.gen(function* () {
      const adapter = yield* OllamaAdapter;

      yield* adapter.startSession({
        threadId: asThreadId("thread-4"),
        runtimeMode: "full-access",
      });

      // Drain the startSession events first
      yield* Stream.runCollect(Stream.take(adapter.streamEvents, 2));

      const exitFiber = yield* Stream.runHead(adapter.streamEvents).pipe(Effect.forkChild);
      yield* adapter.stopSession(asThreadId("thread-4"));

      assert.equal(yield* adapter.hasSession(asThreadId("thread-4")), false);

      const exitEvent = yield* Fiber.join(exitFiber);
      assert.equal(exitEvent._tag, "Some");
      if (exitEvent._tag === "Some") {
        assert.equal(exitEvent.value.type, "session.exited");
        assert.equal(exitEvent.value.threadId, "thread-4");
      }
    }),
  );

  it.effect("stopSession fails for unknown thread", () =>
    Effect.gen(function* () {
      const adapter = yield* OllamaAdapter;
      const result = yield* adapter
        .stopSession(asThreadId("thread-nonexistent"))
        .pipe(Effect.result);

      assert.equal(result._tag, "Failure");
      if (result._tag === "Failure") {
        assert.equal(result.failure._tag, "ProviderAdapterSessionNotFoundError");
      }
    }),
  );

  it.effect("stopAll clears all sessions", () =>
    Effect.gen(function* () {
      const adapter = yield* OllamaAdapter;

      yield* adapter.startSession({
        threadId: asThreadId("thread-5a"),
        runtimeMode: "full-access",
      });
      yield* adapter.startSession({
        threadId: asThreadId("thread-5b"),
        runtimeMode: "full-access",
      });

      yield* adapter.stopAll();

      assert.equal(yield* adapter.hasSession(asThreadId("thread-5a")), false);
      assert.equal(yield* adapter.hasSession(asThreadId("thread-5b")), false);
      assert.deepEqual(yield* adapter.listSessions(), []);
    }),
  );

  it.effect("sendTurn fails for unknown session", () =>
    Effect.gen(function* () {
      const adapter = yield* OllamaAdapter;

      const sendResult = yield* adapter
        .sendTurn({ threadId: asThreadId("t"), input: "hi", attachments: [] })
        .pipe(Effect.result);
      assert.equal(sendResult._tag, "Failure");
      if (sendResult._tag === "Failure") {
        assert.equal(sendResult.failure._tag, "ProviderAdapterSessionNotFoundError");
      }
    }),
  );

  it.effect("stub methods fail with ProviderAdapterRequestError", () =>
    Effect.gen(function* () {
      const adapter = yield* OllamaAdapter;

      const readResult = yield* adapter
        .readThread(asThreadId("t"))
        .pipe(Effect.result);
      assert.equal(readResult._tag, "Failure");
      if (readResult._tag === "Failure") {
        assert.equal(readResult.failure._tag, "ProviderAdapterRequestError");
      }
    }),
  );
});
