# OpenTelemetry Semantic Conventions extensions for gen-AI applications

<a href="https://pypi.org/project/opentelemetry-semantic-conventions-ai/">
    <img src="https://badge.fury.io/py/opentelemetry-semantic-conventions-ai.svg">
</a>

This is an extension of the standard [OpenTelemetry Semantic Conventions](https://github.com/open-telemetry/semantic-conventions) for gen AI applications. It defines additional attributes for spans that are useful for debugging and monitoring prompts, completions, token usage, etc.

## Delegation / authority on agent spans (opt-in)

Multi-agent apps act on someone's behalf. `opentelemetry.semconv_ai.delegation` lets the
application declare *on whose behalf* and *under which grant* an agent run happens; the
OpenAI Agents and LangChain/LangGraph instrumentations then record it on agent and handoff
spans. Nothing is recorded unless you opt in, and only identifiers and hashes are accepted:
values that look like tokens are rejected and the scope itself is never stored.

```python
from opentelemetry.semconv_ai.delegation import delegation, hash_chain, hash_scope

with delegation(
    root_principal="user:42",                # who the chain acts for (an id, never a token)
    chain_id="dlg_7f3a",                     # reference to the verified delegation chain
    scope_hash=hash_scope(["crm:read", "email:send"]),
    depth=1,                                 # optional: delegation hops so far
    actor="agent:triage",                    # optional: the agent acting right now
    chain_hash=hash_chain(verified_hops),    # optional: digest of the verified chain
    credential_ref="txn:9c1e",               # optional: id of the credential that carried it
):
    Runner.run_sync(triage_agent, "Refund order 1234")
```

Each hop can declare its own scope. A nested block with a `scope_hash` also records the
enclosing block's `scope_hash` as `parent_scope_hash`, so a verifier that holds the scopes
can check that authority only narrowed from hop to hop:

```python
with delegation("user:42", scope_hash=hash_scope(["crm:read", "email:send"])):
    # handoff to the billing agent with a narrower grant
    with delegation(
        "user:42",
        actor="agent:billing",
        depth=2,
        scope_hash=hash_scope(["crm:read"]),
        credential_ref="spiffe://example.org/agent/billing",
    ):
        ...  # spans here carry scope_hash and parent_scope_hash
```

### Narrowing the delegation in an OpenAI Agents handoff

To give the agent you hand off to a narrower grant, call `attach_delegation` (not a
`with delegation(...)` block) from an `on_handoff` callback: `RunHooks.on_handoff`,
`AgentHooks.on_handoff` or the `handoff(agent, on_handoff=...)` callback. The OpenAI Agents
instrumentation then records the narrowed values on the next agent's span (with the previous
hop's `scope_hash` as `parent_scope_hash`) and keeps them current while that agent runs, so
its own handoffs chain from it:

```python
from agents import RunHooks
from opentelemetry.semconv_ai.delegation import attach_delegation, hash_scope


class DelegationHooks(RunHooks):
    async def on_handoff(self, context, from_agent, to_agent):
        attach_delegation(
            "user:42",
            actor=f"agent:{to_agent.name}",
            depth=2,
            scope_hash=hash_scope(grants_for(to_agent)),
            credential_ref=exchange_id_for(to_agent),
        )
```

Why this needs instrumentation support: the Agents SDK runs `on_handoff` hooks in their own
asyncio task (`asyncio.gather` / `gather_with_cancel` wrap each coroutine in a `Task`). Per
[PEP 567](https://peps.python.org/pep-0567/) a task works on a *copy* of the caller's
context, so a plain `attach()` there never reaches the task that creates the next agent's
spans. While a handoff runs, the instrumentation puts a carrier in the context
(`DELEGATION_HANDOFF_CARRIER_KEY`); `attach_delegation` reports what it attaches to it, and
the instrumentation hands that value to the next agent span of the same trace.

Behaviour and caveats:

* The value only reaches the agent the handoff targets, in the same Agents SDK trace. Runs in
  different traces (including concurrent ones) never see each other's values.
* The handoff span itself records the delegation in effect when the handoff *started*; the
  narrowed one appears on the target agent's span.
* A `with delegation(...)` block that ends inside the hook is withdrawn when it exits and is
  not handed on. If more than one hook attaches, the most recent attach still in place when
  the handoff ends wins.
* Attaches that happen after the handoff ended (e.g. from a task the hook left running) are
  ignored.
* If two handoffs to the same agent name overlap inside one trace (several concurrent runs
  sharing one explicit `trace()`), neither narrowed value is applied: the target agent spans
  keep the inherited delegation rather than risk recording the wrong grant.
* This needs both this package and `opentelemetry-instrumentation-openai-agents` at versions
  that include the carrier; with older versions the hook's attach is simply not visible to
  the next agent (the previous behaviour).
* Other frameworks: the carrier is only set by the OpenAI Agents instrumentation. Elsewhere,
  attach the narrower delegation in the task that creates the next agent's spans.

### Recording authorization decisions

To record a pre-tool authorization decision, call `record_authorization` from your own
tool guard before the tool runs. It annotates the current span (or the one you pass).
The decision is `allow`, `deny`, or `escalate` for an action held until a human (or another
out-of-band approver) decides:

```python
from opentelemetry.semconv_ai.delegation import AuthorizationReason, record_authorization

if policy.needs_approval(tool_name, scope):
    record_authorization("escalate", reason=AuthorizationReason.SCOPE_EXCEEDED)
    return await request_human_approval(tool_name)
if not policy.allows(tool_name, scope):
    record_authorization("deny", reason=AuthorizationReason.SCOPE_EXCEEDED)
    raise PermissionError(tool_name)
record_authorization("allow")
```

A `reason` is optional and only accepted with `deny` or `escalate`. It must be a short
machine-readable code (lowercase letters, digits and `_ . : -`, at most 64 characters);
free text and token-shaped values are rejected so user input or secrets can't leak into
traces. To keep traces comparable across applications, prefer the recommended codes in
`AuthorizationReason` (also exported as the `RECOMMENDED_AUTHORIZATION_REASONS` set, and
importable from `opentelemetry.semconv_ai`). Any other code of that shape is still accepted.

| Reason code | `AuthorizationReason` | Meaning |
|---|---|---|
| `scope_exceeded` | `SCOPE_EXCEEDED` | The action needs more authority than the delegated scope grants |
| `depth_exceeded` | `DEPTH_EXCEEDED` | The delegation chain is deeper than the policy allows |
| `revoked` | `REVOKED` | The grant / credential that carried the authority was revoked |
| `expired` | `EXPIRED` | The grant / credential that carried the authority has expired |
| `contained` | `CONTAINED` | The agent was contained (quarantined / kill-switched) by a policy |

### Attributes

| Attribute | Type | Description |
|---|---|---|
| `traceloop.delegation.root_principal` | string | Principal at the root of the delegation chain |
| `traceloop.delegation.chain_id` | string | Reference to the delegation chain, for out-of-band verification |
| `traceloop.delegation.scope_hash` | string | `<algorithm>:<hex digest>` of the granted scope |
| `traceloop.delegation.depth` | int | Number of delegation hops |
| `traceloop.delegation.actor` | string | Agent / service acting right now |
| `traceloop.delegation.chain_hash` | string | `<algorithm>:<hex digest>` of the verified delegation chain (order-sensitive) |
| `traceloop.delegation.parent_scope_hash` | string | `scope_hash` of the enclosing hop, recorded next to this hop's own `scope_hash` |
| `traceloop.delegation.credential_ref` | string | Opaque reference to the credential that carried the authority (e.g. a token exchange id, VAID or SPIFFE ID); never the credential itself |
| `traceloop.authz.decision` | string | `allow`, `deny` or `escalate` (held for human approval), recorded by the app's tool guard before the tool runs |
| `traceloop.authz.reason` | string | Short machine-readable code for a denial or escalation, e.g. `scope_exceeded` (see the recommended codes above) |

These live under the `traceloop.*` namespace until the OpenTelemetry GenAI semantic
conventions define an equivalent. The value is kept in the in-process OpenTelemetry
`Context` (not Baggage), so it is never sent to other services in request headers.
